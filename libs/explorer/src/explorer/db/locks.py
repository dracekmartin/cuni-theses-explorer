"""The keys of the PostgreSQL advisory locks that the programs take, all in one list.

Only one session at a time holds an exclusive lock on a key. Both callers ask with
`pg_try_advisory_lock`, which returns false instead of waiting, so work that took the key
of another kind of work would be turned away. A new key therefore must not repeat one of
these in the same form: PostgreSQL keeps locks on one 64-bit key apart from locks on two
32-bit keys.
"""

# One 64-bit key that `migrate` holds while it applies migrations, so that two runs never
# apply them at once.
MIGRATION_LOCK = 4_242_001
# The first of two 32-bit keys that a run of a batch command holds. The second key is
# `hashtext` of the command name, so runs of different commands do not turn each other away.
BATCH_RUN_LOCK = 4_242_002
