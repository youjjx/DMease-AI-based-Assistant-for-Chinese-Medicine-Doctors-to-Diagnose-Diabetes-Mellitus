from pathlib import Path

from streamlit.testing.v1 import AppTest

from dmease.auth import AuthStore
from dmease.patient_db import PatientDatabase


def test_compact_analysis_uses_packaged_network_and_persists_trace(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("DMEASE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DMEASE_EVIDENCE_BUNDLE", str(root/"experiments/v5/planning_features.json"))
    AuthStore(tmp_path/"accounts.db").bootstrap("operator", "Example-login-1234")
    app = AppTest.from_file(str(root/"app.py"), default_timeout=90).run()

    def widget(elements, label):
        return next(w for w in elements if w.label == label)

    widget(app.text_input, "账号").set_value("operator")
    widget(app.text_input, "密码").set_value("Example-login-1234")
    widget(app.button, "登录").click().run()
    widget(app.button, "新建辅助分析").click().run()
    widget(app.text_input, "患者标识 *").set_value("公开检索流程测试")
    widget(app.text_area, "主诉与症状描述 *").set_value("口渴，乏力，尿频")
    widget(app.multiselect, "本次明确禁用中药").set_value(["丹参"])
    widget(app.selectbox, "选择策略").set_value("分子紧凑型KAN/PPO")
    widget(app.button, "开始辅助分析").click().run()
    assert not app.exception and not app.error
    result = app.session_state["analysis_result"].metadata["molecular_evidence"]
    assert result["used"] == "network" and result["model"]["iteration"] > 0
    assert result["selected"] and "丹参" not in result["selected"]
    assert result["steps"][0]["local_action_feature_gradient"]
    assert not result.get("guard_comparison")
    widget(app.radio, "分析步骤").set_value("4 约束与保存").run()
    widget(app.checkbox, "已核对本次输入、约束提示与结果使用范围").check()
    widget(app.button, "保存本次分析").click().run()
    saved = PatientDatabase(tmp_path/"patients.db").get(app.session_state["saved_id"], owner="operator")
    assert saved["metadata"]["molecular_evidence"] == result
    app.sidebar.radio[0].set_value("研究复现").run()
    widget(app.radio, "研究工作区").set_value("成分结构与分子推荐").run()
    widget(app.selectbox, "分子研究项目").set_value("实验结果").run()
    assert not app.exception and not app.error
    assert any(w.label == "下载逐步决策与对照结果" for w in app.get("download_button"))
