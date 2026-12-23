=======
History
=======

Unreleased
^^^^^^^^^^

* Forward custom target values, interpolation, and epsilon to latency target
  conversion.

* Broadcast incorrect-class rate targets along the time axis without adding
  extra output dimensions.

* Fix the RSynaptic network example to use recurrent synaptic neurons and
  the current hidden-state initialization API.

* Preserve custom negative on/off target values in rate encoding, including
  delayed targets used for membrane-potential training.

* Fix AssociativeLeaky attenuating or dropping new writes on long sequences.

0.1.2 (2021-02-11)
^^^^^^^^^^^^^^^^^^^

* Alpha-1 release.

0.0.1 (2021-01-20)
^^^^^^^^^^^^^^^^^^^

* First release on PyPI.
