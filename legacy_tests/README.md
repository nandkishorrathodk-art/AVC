# Legacy test suite

These tests cover the repository's older GUI assistant, voice, AVC lexicon,
System 1 prototype, and human-motion experiments. They are kept for historical
regression checks but are outside the active Pure-RGB GUI-Actor VLA suite.

The default pytest discovery is limited to `tests/`. Run this suite explicitly
when working on those legacy modules:

```powershell
py -m pytest legacy_tests -q
```
