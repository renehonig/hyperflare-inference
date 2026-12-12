------------------------- MODULE SharedResident -------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Replicas, MaxGeneration
VARIABLE state

None == 0
Initial ==
    [loader |-> None, generation |-> 0, plane |-> [r \in Replicas |-> 0],
     endpoints |-> {}, responsive |-> {}]
Init == state = Initial

\* Model one plane key. The kernel lock serializes discovery, population, and
\* publication. A successful descriptor transfer retains a reference even if
\* the publisher exits. A stale socket has no endpoint and may be discarded.
Acquire(before, after, r) ==
    /\ before.loader = None /\ before.plane[r] = 0
    /\ after = [before EXCEPT !.loader = r]

Populate(before, after, r) ==
    /\ before.loader = r /\ before.plane[r] = 0
    /\ before.endpoints = {} /\ before.generation < MaxGeneration
    /\ after = [before EXCEPT !.generation = @ + 1,
                              !.plane[r] = before.generation + 1]

Attach(before, after, r, peer) ==
    /\ before.loader = r /\ before.plane[r] = 0
    /\ peer \in before.responsive
    /\ after = [before EXCEPT !.plane[r] = before.plane[peer]]

Publish(before, after, r) ==
    /\ before.loader = r /\ before.plane[r] # 0
    /\ after = [before EXCEPT !.loader = None, !.endpoints = @ \cup {r},
                              !.responsive = @ \cup {r}]

Pause(before, after, r) ==
    /\ r \in before.responsive
    /\ after = [before EXCEPT !.responsive = @ \ {r}]

Timeout(before, after, r) ==
    /\ before.loader = r /\ before.plane[r] = 0 /\ before.endpoints # {}
    /\ after = [before EXCEPT !.loader = None]

Exit(before, after, r) ==
    /\ before.loader = r \/ before.plane[r] # 0
    /\ after = [before EXCEPT !.loader = IF @ = r THEN None ELSE @,
                              !.plane[r] = 0, !.endpoints = @ \ {r},
                              !.responsive = @ \ {r}]

Next ==
    \E r \in Replicas :
        Acquire(state, state', r) \/ Populate(state, state', r)
        \/ (\E peer \in Replicas : Attach(state, state', r, peer))
        \/ Publish(state, state', r) \/ Pause(state, state', r)
        \/ Timeout(state, state', r) \/ Exit(state, state', r)

Spec == Init /\ [][Next]_state

SingleGeneration == Cardinality({state.plane[r] : r \in Replicas} \ {0}) <= 1

MappedReplicas ==
    /\ state.responsive \subseteq state.endpoints
    /\ state.endpoints = {r \in Replicas \ {state.loader} : state.plane[r] # 0}

=============================================================================
