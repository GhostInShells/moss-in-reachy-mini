"""VisionInferSettings 单测。"""

from settings import VisionInferSettings


class TestVisionInferSettings:
    def test_default_values(self):
        s = VisionInferSettings()
        assert s.port == 19876
        assert s.host == "127.0.0.1"

    def test_conf_name(self):
        assert VisionInferSettings.conf_name() == "vision_infer"

    def test_custom_port(self):
        s = VisionInferSettings(port=9999)
        assert s.port == 9999
        assert s.host == "127.0.0.1"

    def test_custom_host(self):
        s = VisionInferSettings(host="0.0.0.0")
        assert s.host == "0.0.0.0"

    def test_roundtrip_json(self):
        s = VisionInferSettings(port=8888, host="10.0.0.1")
        data = s.model_dump()
        s2 = VisionInferSettings(**data)
        assert s2.port == 8888
        assert s2.host == "10.0.0.1"
