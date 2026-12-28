"""Course patient simulator owned by the user module: PatientEnvV2 sessions orchestrated by PatientCourse.

``v2`` is the version the T3 and natural-v02 conversation generators run; ``v2_tuned``
keeps the v2 interface and changes only state-dynamics parameters. Both are standalone
(standard library plus ``openai``), e.g.
``from user.patient_env.v2.course.bridge import CoursePatientAdapter``.
Sources, hashes and the few recorded edits are listed in ``SOURCES.json``; see README.md.
"""
