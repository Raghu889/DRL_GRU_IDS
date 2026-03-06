from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from configs.config import Config


def balance_data(X, y):

    samplers = {
        "smote": SMOTE(),
        "borderline": BorderlineSMOTE(),
        "adasyn": ADASYN()
    }

    sampler = samplers.get(Config.BALANCE_METHOD, SMOTE())

    X_res, y_res = sampler.fit_resample(X, y)

    return X_res, y_res