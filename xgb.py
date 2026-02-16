import warnings

import numpy as np
import pandas as pd
import optuna
from optuna.exceptions import ExperimentalWarning
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from optuna.pruners import MedianPruner
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=ExperimentalWarning)

# 读取数据
filename = "D:\Python_study\AIcourse\kobeShot\data.csv.zip"
raw = pd.read_csv(filename)

# 特征工程
raw['dist'] = np.sqrt(raw['loc_x'] ** 2 + raw['loc_y'] ** 2)
loc_x_zero = raw['loc_x'] == 0
raw['angle'] = np.pi / 2
raw.loc[~loc_x_zero, 'angle'] = np.arctan(raw.loc[~loc_x_zero, 'loc_y'] / raw.loc[~loc_x_zero, 'loc_x'])
raw['remaining_time'] = raw['minutes_remaining'] * 60 + raw['seconds_remaining']
raw['season'] = raw['season'].apply(lambda x: int(x.split('-')[1]))

drops = ['shot_id', 'team_id', 'team_name', 'shot_zone_area', 'shot_zone_range', 'shot_zone_basic',
         'matchup', 'lon', 'lat', 'seconds_remaining', 'minutes_remaining',
         'shot_distance', 'loc_x', 'loc_y', 'game_event_id', 'game_id', 'game_date']
raw = raw.drop(columns=drops)

categorical_vars = ['action_type', 'combined_shot_type', 'shot_type', 'opponent', 'period', 'season']
raw = pd.get_dummies(raw, columns=categorical_vars)

# 分离训练和预测数据集
df = raw[pd.notnull(raw['shot_made_flag'])]
train = df.drop(columns=['shot_made_flag'])
train_y = df['shot_made_flag']
submission = raw[pd.isnull(raw['shot_made_flag'])].drop(columns=['shot_made_flag'])


# 定义优化函数
def objective(trial):
    print("Starting a new trial...")

    # 优化 XGBoost 参数
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 300),
    }

    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', XGBClassifier(**params, random_state=42, use_label_encoder=False, eval_metric='logloss'))
    ])

    # 输出交叉验证的过程
    print("Performing cross-validation...")
    score = cross_val_score(clf, train, train_y, n_jobs=-1, cv=3, scoring='accuracy')
    accuracy = score.mean()
    print(f"Trial completed with accuracy: {accuracy}")
    return accuracy


# 创建一个 Optuna 学习器实例，并进行优化
study = optuna.create_study(direction='maximize', pruner=MedianPruner())
study.optimize(objective, n_trials=100)

# 输出最佳的参数
print('Best trial:', study.best_trial.params)

# 使用最佳参数训练模型
best_params = study.best_trial.params
model = XGBClassifier(**best_params, random_state=42, use_label_encoder=False, eval_metric='logloss')
model.fit(train, train_y)

# 进行预测
predictions = model.predict_proba(submission)[:, 1]

# 保存预测结果
submission_file = pd.read_csv("sample_submission.csv")
submission_file['shot_made_flag'] = predictions
submission_file.to_csv("xgb_submission.csv", index=False)

print("xgb_submission.csv has been saved.")



# 获取完成的试验
completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]

# 获取每个试验的 n_estimators, max_depth, learning_rate 和准确率
n_estimators_values = [trial.params['n_estimators'] for trial in completed_trials]
max_depth_values = [trial.params['max_depth'] for trial in completed_trials]
learning_rate_values = [trial.params['learning_rate'] for trial in completed_trials]
accuracies = [trial.value for trial in completed_trials]
trial_numbers = list(range(1, len(completed_trials) + 1))

# 函数来创建折线图
def plot_param_vs_accuracy(trial_numbers, param_values, accuracies, param_name, ax):
    color = 'tab:red'
    ax.set_xlabel('Trial Number')
    ax.set_ylabel(param_name, color=color)
    ax.plot(trial_numbers, param_values, color=color)
    ax.tick_params(axis='y', labelcolor=color)

    ax2 = ax.twinx()  # 实例化共享相同x轴的第二个轴
    color = 'tab:blue'
    ax2.set_ylabel('Accuracy', color=color)  # 我们已经为右侧y轴设置了标签
    ax2.plot(trial_numbers, accuracies, color=color)
    ax2.tick_params(axis='y', labelcolor=color)

    ax2.set_title(f'{param_name} and Accuracy over Trials')

# 创建图表
fig, axs = plt.subplots(3, 1, figsize=(10, 15))

# 绘制每个参数对准确率的影响
plot_param_vs_accuracy(trial_numbers, n_estimators_values, accuracies, 'n_estimators', axs[0])
plot_param_vs_accuracy(trial_numbers, max_depth_values, accuracies, 'max_depth', axs[1])
plot_param_vs_accuracy(trial_numbers, learning_rate_values, accuracies, 'learning_rate', axs[2])

fig.tight_layout()  # 为了适应图形区域
plt.show()
