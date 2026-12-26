"""
src/daemon/recommender

One engine for every "what should come next" question: where you are + where you want to be + what is known -> a short ranked list of one kind of thing.

  spec.py     what a kind is (data, validated): its slots, its item fields, how many it shows.
  engine.py   the work, in code: numbered evidence in, structured candidates from the model (or straight from the evidence when there is no model), checked and ranked in code.
  store.py    what was kept and what was turned down, so the same thing is not offered twice.
  kinds.py    the kinds and where each one's state comes from.

Nothing in here touches the network. Everything a recommendation stands on is something ASH already holds on this machine; a kind that would need the web must say so in its spec and
must still answer, from what is local, when there is no connection.
"""
