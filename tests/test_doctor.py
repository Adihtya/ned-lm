from ned.doctor import check_device


def test_cpu_forward_and_backward():
    result = check_device("cpu")
    assert result.device.type == "cpu"
    assert result.tolist() == [[6.0, 6.0], [6.0, 6.0]]
