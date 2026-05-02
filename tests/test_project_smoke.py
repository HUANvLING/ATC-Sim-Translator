from pathlib import Path


def test_expected_project_directories_exist():
    for path in [
        "app/desktop",
        "services/audio",
        "services/asr",
        "services/nlu",
        "services/tts",
        "packages/schema",
        "tests/audio-fixtures",
        "docs",
    ]:
        assert Path(path).exists()
