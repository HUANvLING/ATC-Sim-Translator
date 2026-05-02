from services.audio.devices import AudioDevice, format_devices


def test_format_devices_marks_loopback():
    text = format_devices(
        [
            AudioDevice(
                name="Speakers (Realtek) loopback",
                kind="input",
                host_api="WASAPI",
                index=3,
                is_loopback=True,
                channels=2,
                sample_rate=48000,
            )
        ]
    )

    assert "loopback" in text
    assert "yes" in text
    assert "Speakers (Realtek)" in text
