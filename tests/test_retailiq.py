import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
from retailiq.data import validate, demo_data, load_m5
from retailiq.features import training_features, next_day_features, FEATURES
from retailiq.forecast import forecast, fit_model
from retailiq.metrics import score, improvement
from retailiq.pipeline import split_history, run


class RetailIQTests(unittest.TestCase):
    def setUp(self):
        self.data = demo_data(days=125)
        self.data = self.data[self.data.series.isin(self.data.series.unique()[:3])].copy()

    def test_no_current_or_future_target_leakage(self):
        day = self.data.date.min() + pd.Timedelta(days=40)
        original = training_features(self.data)
        changed = self.data.copy()
        changed.loc[changed.date >= day, "sales"] += 10000
        altered = training_features(changed)
        np.testing.assert_allclose(original.loc[original.date == day, FEATURES[1:]],
                                   altered.loc[altered.date == day, FEATURES[1:]])

    def test_feature_consistency(self):
        day = self.data.date.min() + pd.Timedelta(days=40)
        past = self.data[self.data.date < day].sort_values(["series","date"])
        groups = list(past.groupby("series"))
        future = next_day_features([k for k,g in groups],[g.sales.to_list() for k,g in groups],day)
        train = training_features(self.data)
        train = train[train.date == day].sort_values("series")
        np.testing.assert_allclose(future[FEATURES[1:]], train[FEATURES[1:]])

    def test_split_and_recursive(self):
        train, val, test = split_history(self.data, 28)
        self.assertLess(train.date.max(), val.date.min())
        self.assertLess(val.date.max(), test.date.min())
        self.assertEqual(test.date.nunique(), 28)
        pred = forecast("Naive", None, train, 28)
        expected = train.groupby("series").sales.last()
        self.assertEqual(len(pred), len(val))
        self.assertTrue(np.allclose(pred.prediction, pred.series.map(expected)))
        ma = forecast("Moving Average",None,train,2)
        for key, g in train.groupby("series"):
            last = g.sort_values("date").sales.to_numpy()[-7:]
            first = last.mean()
            second = np.append(last[1:],first).mean()
            np.testing.assert_allclose(ma[ma.series == key].prediction,[first,second])

    def test_scores(self):
        result = score([0,2],[1,3])
        self.assertEqual(result["RMSE"],1)
        self.assertEqual(result["MAE"],1)
        self.assertEqual(result["MAPE"],50)
        self.assertEqual(result["WMAPE"],100)
        self.assertIsNone(score([0],[1])["MAPE"])
        self.assertIsNone(improvement(0,1))
        self.assertEqual(improvement(4,3),25)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            validate(pd.concat([self.data,self.data.iloc[:1]]))
        with self.assertRaises(ValueError):
            validate(self.data.drop(index=self.data.index[10]))

    def test_m5_adapter_fixture(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            pd.DataFrame({"store_id":["A","B","C"],"item_id":["a","b","c"],"d_1":[1,2,3],"d_2":[2,3,4],"d_3":[4,5,6]}).to_csv(p/"sales_train_evaluation.csv",index=False)
            pd.DataFrame({"d":["d_1","d_2","d_3"],"date":pd.date_range("2024-01-01",periods=3)}).to_csv(p/"calendar.csv",index=False)
            actual=load_m5(p,max_series=2,days=2)
            self.assertEqual(len(actual),4)
            self.assertEqual(actual.date.min(),pd.Timestamp("2024-01-02"))

    def test_pipeline_outputs(self):
        with TemporaryDirectory() as temp:
            meta=run(self.data,temp,"Synthetic demo",28,["Naive","Moving Average","Linear Regression"])
            self.assertEqual(meta["records"],len(self.data))
            self.assertEqual(meta["models_compared"],3)
            self.assertEqual(meta["engineered_numeric_features"],14)
            metrics=pd.read_csv(Path(temp)/"metrics.csv")
            self.assertEqual(len(metrics),6)
            forecast_frame=pd.read_csv(Path(temp)/"future.csv")
            self.assertEqual(len(forecast_frame),84)
            self.assertTrue((forecast_frame.prediction >= 0).all())
            self.assertEqual(json.loads((Path(temp)/"summary.json").read_text())["winner"],meta["winner"])

if __name__ == "__main__":
    unittest.main()
