/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Same-user descriptor exchange for immutable resident table planes.

use std::{
    fs::{self, File, OpenOptions},
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{
            ffi::OsStrExt,
            fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::Arc,
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use blake2::{Blake2b512, Digest};

use super::Plane;

const POPULATION_WAIT: Duration = Duration::from_secs(300);
const RETRY_DELAY: Duration = Duration::from_millis(50);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(5);
const PEER_TIMEOUT: Duration = Duration::from_millis(500);

pub(crate) struct SharedResident {
    directory: PathBuf,
    core_digest: [u8; 32],
}

fn private_directory(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    // SAFETY: geteuid has no arguments or preconditions.
    let uid = unsafe { libc::geteuid() };
    if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o777 != 0o700 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "shared embedding directory must be owned by the serving user with mode 0700: {}",
                path.display(),
            ),
        ));
    }
    Ok(())
}

impl SharedResident {
    pub(crate) fn new(directory: &Path, core_digest: [u8; 32]) -> io::Result<Self> {
        private_directory(directory)?;
        Ok(Self {
            directory: directory.canonicalize()?,
            core_digest,
        })
    }

    pub(super) fn plane(&self, files: &[Arc<File>], plane: &Plane) -> io::Result<PlaneDirectory> {
        let mut digest = Blake2b512::new();
        digest.update(b"flare-resident-embedding-v1");
        digest.update(self.core_digest);
        digest.update((plane.nbytes as u64).to_le_bytes());
        digest.update((plane.row_bytes as u64).to_le_bytes());
        for segment in &plane.segments {
            let metadata = files
                .get(segment.file)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "embedding plane references an unknown file",
                    )
                })?
                .metadata()?;
            for value in [
                metadata.dev(),
                metadata.ino(),
                segment.offset,
                segment.nbytes as u64,
            ] {
                digest.update(value.to_le_bytes());
            }
        }
        let key: String = digest.finalize()[..16]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        PlaneDirectory::lock(self.directory.join(key))
    }
}

pub(super) struct PlaneDirectory {
    path: PathBuf,
    _lock: File,
}

impl PlaneDirectory {
    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn lock(path: PathBuf) -> io::Result<Self> {
        match fs::DirBuilder::new().mode(0o700).create(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        private_directory(&path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path.join("lock"))?;
        wait_for_plane_lock(&lock, Instant::now() + POPULATION_WAIT)?;
        Ok(Self { path, _lock: lock })
    }

    pub(super) fn discover(&self) -> io::Result<Option<File>> {
        let deadline = Instant::now() + DISCOVERY_TIMEOUT;
        let mut paths = Vec::new();
        for entry in fs::read_dir(&self.path)? {
            let entry = entry?;
            let path = entry.path();
            if !path.extension().is_some_and(|ext| ext == "sock") {
                continue;
            }
            match entry.file_type() {
                Ok(kind) if kind.is_socket() => paths.push(path),
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        paths.sort_unstable();

        let mut retry = Vec::new();
        loop {
            for path in paths.drain(..) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(discovery_timeout());
                }
                let stream = match connect_nonblocking(&path) {
                    Ok(stream) => stream,
                    Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                        // The lock excludes another loader replacing this directory entry.
                        match fs::remove_file(&path) {
                            Ok(()) => {}
                            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                            Err(error) => return Err(error),
                        }
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) if peer_unavailable(&error) => {
                        retry.push(path);
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                check_peer_uid(&stream)?;
                stream.set_read_timeout(Some(remaining.min(PEER_TIMEOUT)))?;
                stream.set_nonblocking(false)?;
                match receive_descriptor(&stream) {
                    Ok(Some(file)) => return Ok(Some(file)),
                    Ok(None) => retry.push(path),
                    Err(error) if peer_unavailable(&error) => retry.push(path),
                    Err(error) => return Err(error),
                }
            }
            if retry.is_empty() {
                return Ok(None);
            }
            // A disconnect can race with shutdown. Recheck unresolved endpoints,
            // but never populate while one may still own the table.
            if Instant::now() >= deadline {
                return Err(discovery_timeout());
            }
            std::mem::swap(&mut paths, &mut retry);
            thread::sleep(RETRY_DELAY.min(deadline.saturating_duration_since(Instant::now())));
        }
    }

    pub(super) fn publish(&self, file: &File) -> io::Result<Publication> {
        let file = file.try_clone()?;
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_nanos();
        let path = self
            .path
            .join(format!("{:x}-{timestamp:x}.sock", std::process::id()));
        let (wake, stop) = UnixStream::pair()?;
        let listener = UnixListener::bind(&path)?;
        if let Err(error) = listener.set_nonblocking(true) {
            let _ = fs::remove_file(&path);
            return Err(error);
        }
        let listener = Arc::new(listener);
        let worker_listener = Arc::clone(&listener);
        let worker = thread::Builder::new()
            .name("flare-embedding-share".into())
            .spawn(move || {
                if let Err(error) = serve_descriptors(&worker_listener, stop, file, |listener| {
                    listener.accept().map(|(stream, _)| stream)
                }) {
                    eprintln!("embedding descriptor listener stopped: {error}");
                }
            });
        match worker {
            Ok(worker) => Ok(Publication {
                path,
                wake,
                _listener: listener,
                worker: Some(worker),
            }),
            Err(error) => {
                let _ = fs::remove_file(&path);
                Err(error)
            }
        }
    }
}

fn wait_for_plane_lock(lock: &File, deadline: Instant) -> io::Result<()> {
    loop {
        // SAFETY: File owns the live descriptor for the lock file.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if !matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
        ) {
            return Err(error);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for shared embedding plane population lock",
            ));
        }
        thread::sleep(remaining.min(RETRY_DELAY));
    }
}

fn discovery_timeout() -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        "embedding descriptor discovery timed out",
    )
}

fn peer_unavailable(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock
            | io::ErrorKind::TimedOut
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::Interrupted
    ) || error.raw_os_error() == Some(libc::EINPROGRESS)
}

fn connect_nonblocking(path: &Path) -> io::Result<UnixStream> {
    let path = path.as_os_str().as_bytes();
    // SAFETY: Zero initializes sockaddr_un, including the pathname terminator.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if path.len() >= address.sun_path.len() || path.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid embedding descriptor socket path",
        ));
    }
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (out, &byte) in address.sun_path.iter_mut().zip(path) {
        *out = byte as libc::c_char;
    }
    // SAFETY: socket returns a new file descriptor on success.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: Ownership transfers from the successful socket call.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: address lives for the call and is a complete Linux Unix socket address.
    if unsafe {
        libc::connect(
            fd.as_raw_fd(),
            (&address as *const libc::sockaddr_un).cast(),
            size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(UnixStream::from(fd))
}

fn check_peer_uid(socket: &UnixStream) -> io::Result<()> {
    // SAFETY: Zero initializes the kernel's output structure.
    let mut credential: libc::ucred = unsafe { std::mem::zeroed() };
    let mut size = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: Both output pointers are writable and size describes credential.
    if unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut credential as *mut libc::ucred).cast(),
            &mut size,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: geteuid has no arguments or preconditions.
    let uid = unsafe { libc::geteuid() };
    if size as usize != size_of::<libc::ucred>() || credential.uid != uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "embedding descriptor peer must have the serving UID",
        ));
    }
    Ok(())
}

fn serve_descriptors(
    listener: &UnixListener,
    stop: UnixStream,
    file: File,
    mut accept: impl FnMut(&UnixListener) -> io::Result<UnixStream>,
) -> io::Result<()> {
    let mut descriptors = [
        libc::pollfd {
            fd: stop.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    loop {
        // SAFETY: Both descriptors belong to live sockets and the array has two elements.
        if unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) } < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        if descriptors[0].revents != 0 {
            return Ok(());
        }
        if descriptors[1].revents != libc::POLLIN {
            return Err(io::Error::other(
                "embedding descriptor listener unavailable",
            ));
        }
        let socket = match accept(listener) {
            Ok(socket) => socket,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                ) =>
            {
                continue;
            }
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EMFILE | libc::ENFILE | libc::ENOBUFS | libc::ENOMEM)
                ) =>
            {
                if publication_stopped(&mut descriptors[0])? {
                    return Ok(());
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        if check_peer_uid(&socket).is_ok() {
            let _ = send_descriptor(&socket, &file);
        }
    }
}

fn publication_stopped(stop: &mut libc::pollfd) -> io::Result<bool> {
    // SAFETY: Stop refers to a live socket, and poll writes to one pollfd.
    let result = unsafe { libc::poll(stop, 1, RETRY_DELAY.as_millis() as libc::c_int) };
    if result < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(result > 0)
}

pub(super) struct Publication {
    path: PathBuf,
    wake: UnixStream,
    // Preserve the live endpoint if its worker exits while the table is mapped.
    _listener: Arc<UnixListener>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for Publication {
    fn drop(&mut self) {
        let _ = self.wake.shutdown(std::net::Shutdown::Both);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = fs::remove_file(&self.path);
    }
}

const DESCRIPTOR_BYTES: u32 = size_of::<libc::c_int>() as u32;
const CONTROL_BYTES: usize = unsafe { libc::CMSG_SPACE(DESCRIPTOR_BYTES) } as usize;
type Control = [usize; CONTROL_BYTES.div_ceil(size_of::<usize>())];

fn message(byte: &mut u8, iov: &mut libc::iovec, control: &mut Control) -> libc::msghdr {
    *iov = libc::iovec {
        iov_base: std::ptr::from_mut(byte).cast(),
        iov_len: 1,
    };
    // SAFETY: All members accept zero; nonempty buffers are set below.
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = iov;
    message.msg_iovlen = 1;
    message.msg_control = control.as_mut_ptr().cast();
    message.msg_controllen = CONTROL_BYTES;
    message
}

fn send_descriptor(socket: &UnixStream, file: &File) -> io::Result<()> {
    let (mut byte, mut control) = (0, Control::default());
    let mut iov = libc::iovec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    };
    let message = message(&mut byte, &mut iov, &mut control);
    // SAFETY: The aligned control buffer has CMSG_SPACE bytes for one descriptor.
    let count = unsafe {
        let header = libc::CMSG_FIRSTHDR(&message);
        (*header).cmsg_len = libc::CMSG_LEN(DESCRIPTOR_BYTES) as usize;
        (*header).cmsg_level = libc::SOL_SOCKET;
        (*header).cmsg_type = libc::SCM_RIGHTS;
        libc::CMSG_DATA(header)
            .cast::<libc::c_int>()
            .write_unaligned(file.as_raw_fd());
        libc::sendmsg(
            socket.as_raw_fd(),
            &message,
            libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT,
        )
    };
    if count == 1 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn receive_descriptor(socket: &UnixStream) -> io::Result<Option<File>> {
    let (mut byte, mut control) = (0, Control::default());
    let mut iov = libc::iovec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    };
    let mut message = message(&mut byte, &mut iov, &mut control);
    // SAFETY: message points to the live iovec and aligned control buffer.
    let count = unsafe { libc::recvmsg(socket.as_raw_fd(), &mut message, libc::MSG_CMSG_CLOEXEC) };
    if count < 0 {
        return Err(io::Error::last_os_error());
    }
    if count == 0 {
        return Ok(None);
    }
    let mut files = Vec::new();
    // SAFETY: The kernel initialized the returned ancillary headers and their descriptor arrays.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&message);
        while let Some(item) = header.as_ref() {
            if item.cmsg_level == libc::SOL_SOCKET && item.cmsg_type == libc::SCM_RIGHTS {
                let descriptors =
                    (item.cmsg_len - libc::CMSG_LEN(0) as usize) / size_of::<libc::c_int>();
                for index in 0..descriptors {
                    let fd = libc::CMSG_DATA(header)
                        .cast::<libc::c_int>()
                        .add(index)
                        .read_unaligned();
                    files.push(File::from_raw_fd(fd));
                }
            }
            header = libc::CMSG_NXTHDR(&message, header);
        }
    }
    if message.msg_flags & libc::MSG_CTRUNC != 0 || files.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected one embedding table descriptor",
        ));
    }
    Ok(files.pop())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_recovers_after_fd_exhaustion() {
        use std::os::linux::net::SocketAddrExt;

        let name = format!("flare-fd-retry-test-{}", std::process::id());
        let addr = std::os::unix::net::SocketAddr::from_abstract_name(name).unwrap();
        let listener = UnixListener::bind_addr(&addr).unwrap();
        listener.set_nonblocking(true).unwrap();
        let (wake, stop) = UnixStream::pair().unwrap();
        let file = File::open("/dev/null").unwrap();

        let worker = thread::spawn(move || {
            let mut attempts = 0;
            serve_descriptors(&listener, stop, file, |listener| {
                attempts += 1;
                if attempts == 1 {
                    Err(io::Error::from_raw_os_error(libc::EMFILE))
                } else {
                    listener.accept().map(|(stream, _)| stream)
                }
            })
            .unwrap();
            attempts
        });

        let client = UnixStream::connect_addr(&addr).unwrap();
        client.set_read_timeout(Some(PEER_TIMEOUT)).unwrap();
        let received = receive_descriptor(&client);
        drop(wake);
        assert!(worker.join().unwrap() >= 2);
        assert!(received.unwrap().is_some());
    }

    #[test]
    fn population_lock_times_out_and_can_be_reacquired() {
        // SAFETY: memfd_create receives a valid C string and returns an owned descriptor.
        let fd =
            unsafe { libc::memfd_create(c"flare-plane-lock-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: Ownership transfers from the successful memfd_create call.
        let first = unsafe { File::from_raw_fd(fd) };
        let second = File::open(format!("/proc/self/fd/{fd}")).unwrap();
        wait_for_plane_lock(&first, Instant::now()).unwrap();
        let error = wait_for_plane_lock(&second, Instant::now() + RETRY_DELAY).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        drop(first);
        wait_for_plane_lock(&second, Instant::now() + RETRY_DELAY).unwrap();
    }
}
