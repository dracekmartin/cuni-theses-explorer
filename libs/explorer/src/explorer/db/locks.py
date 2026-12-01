"""The keys of the PostgreSQL advisory locks that the programs take, all in one list.

Only one session at a time holds an exclusive lock on a key, so work that took the key of
another kind of work would be turned away or would wait for it. A new key therefore must
not repeat one of these in the same form: PostgreSQL keeps locks on one 64-bit key apart
from locks on two 32-bit keys.
"""

# One 64-bit key that `migrate` holds while it applies migrations, so that two runs never
# apply them at once. A second run gets false from `pg_try_advisory_lock` and stops.
MIGRATION_LOCK = 4_242_001
# The first of two 32-bit keys that a run of a batch command holds. The second key is
# `hashtext` of the command name, so runs of different commands do not turn each other away.
# A second run of the same command gets false from `pg_try_advisory_lock` and stops.
BATCH_RUN_LOCK = 4_242_002
# The first of two 32-bit keys that a transaction holds while it looks for the build of an
# index spec and starts one. The second key is `hashtext` of the name of the spec. Another
# such transaction for the same spec waits until the first one ends.
INDEX_BUILD_LOCK = 4_242_003
