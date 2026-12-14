import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_INPUT = {
    "LIMIT_BAL": 150000,
    "repayments": [0, 0, 0, 0, 0, 0],
    "bills": [45000, 42000, 40000, 38000, 35000, 32000],
    "payments": [5000, 4500, 4000, 3500, 3000, 3000],
}


class StreamlitPredictionTest(unittest.TestCase):
    def test_sample_customer_can_be_scored_in_the_form(self):
        app = AppTest.from_file(
            str(PROJECT_ROOT / "app.py"),
            default_timeout=60,
        ).run()

        self.assertEqual(
            len(app.exception),
            0,
            [exception.message for exception in app.exception],
        )

        app.number_input[0].set_value(SAMPLE_INPUT["LIMIT_BAL"])
        for index in range(6):
            app.selectbox(key=f"repayment_{index}").set_value(
                SAMPLE_INPUT["repayments"][index]
            )
            app.number_input(key=f"bill_{index}").set_value(
                SAMPLE_INPUT["bills"][index]
            )
            app.number_input(key=f"payment_{index}").set_value(
                SAMPLE_INPUT["payments"][index]
            )

        app.button[0].click().run()

        self.assertEqual(
            len(app.exception),
            0,
            [exception.message for exception in app.exception],
        )
        self.assertEqual(len(app.error), 0, [error.value for error in app.error])

        result = app.session_state["prediction_result"]
        self.assertIn(result["prediction"], (0, 1))
        self.assertEqual(
            result["predicted_class"],
            "Default" if result["prediction"] == 1 else "Non-Default",
        )
        self.assertGreaterEqual(result["default_score"], 0)
        self.assertLessEqual(result["default_score"], 1)

        output = [element.value for element in app.markdown]
        self.assertIn(f"Predicted class: {result['predicted_class']}", output)
        self.assertTrue(any(value.startswith("Default score: ") for value in output))


if __name__ == "__main__":
    unittest.main()
