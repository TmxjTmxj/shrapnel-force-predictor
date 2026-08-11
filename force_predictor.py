import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class ForcePredictor:
    def __init__(self, excel_path):
        """
        初始化力值预测器

        参数:
        excel_path: Excel文件路径
        """
        self.excel_path = r'shuju.xlsx'
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(self, sheet_name=0):
        """
        从Excel加载数据

        参数:
        sheet_name: 工作表名称或索引，默认为第一个工作表
        """
        print("正在加载数据...")
        self.df = pd.read_excel(self.excel_path, sheet_name=sheet_name)
        print(f"数据加载成功！共 {len(self.df)} 条记�?")
        print("\n数据预览:")
        print(self.df.head())
        print("\n数据统计信息:")
        print(self.df.describe())

        # �?查缺失�??
        if self.df.isnull().sum().sum() > 0:
            print("\n警告：数据中存在缺失�?")
            print(self.df.isnull().sum())
            # 处理缺失值（可�?�：删除或填充）
            self.df = self.df.dropna()
            print(f"删除缺失值后剩余 {len(self.df)} 条记�?")

        return self.df

    def prepare_data(self, feature_cols=['H', 'S1', 'S2'], target_col='Force', test_size=0.2, random_state=42):
        """
        准备训练数据

        参数:
        feature_cols: 特征列名列表
        target_col: 目标列名
        test_size: 测试集比�?
        random_state: 随机种子
        """
        print("\n准备训练数据...")

        # �?查列名是否存�?
        for col in feature_cols + [target_col]:
            if col not in self.df.columns:
                raise ValueError(f"�? '{col}' 不存在于数据中�?�可用列: {list(self.df.columns)}")

        # 分离特征和目�?
        X = self.df[feature_cols].values
        y = self.df[target_col].values

        # 划分训练集和测试�?
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 特征标准�?
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        print(f"训练集大�?: {len(self.X_train)} 样本")
        print(f"测试集大�?: {len(self.X_test)} 样本")

        self.feature_cols = feature_cols
        self.target_col = target_col

    def train_models(self):
        """
        训练多种机器学习模型
        """
        print("\n�?始训练模�?...")

        # 定义要训练的模型
        models_to_train = {
            '线�?�回�?': LinearRegression(),
            '岭回�?': Ridge(alpha=1.0),
            'Lasso回归': Lasso(alpha=0.1),
            '随机森林': RandomForestRegressor(n_estimators=100, random_state=42),
            '梯度提升': GradientBoostingRegressor(n_estimators=100, random_state=42),
            '支持向量�?': SVR(kernel='rbf', C=100, gamma=0.001),
            '神经网络': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
        }

        results = []

        for name, model in models_to_train.items():
            print(f"\n训练 {name}...")

            # 训练模型
            if name in ['支持向量�?', '神经网络']:
                # 这些模型�?要标准化的数�?
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
            else:
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)

            # 计算评估指标
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)

            # 交叉验证
            if name in ['支持向量�?', '神经网络']:
                cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5,
                                            scoring='neg_mean_squared_error')
            else:
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5,
                                            scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores.mean())

            self.models[name] = model

            results.append({
                '模型': name,
                'RMSE': rmse,
                'MAE': mae,
                'R²': r2,
                'CV_RMSE': cv_rmse
            })

            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  R²: {r2:.4f}")
            print(f"  交叉验证RMSE: {cv_rmse:.4f}")

        # 创建结果DataFrame
        self.results_df = pd.DataFrame(results)
        self.results_df = self.results_df.sort_values('RMSE')

        print("\n" + "=" * 50)
        print("模型性能对比（按RMSE排序�?:")
        print(self.results_df.to_string(index=False))

        # 选择�?佳模�?
        self.best_model_name = self.results_df.iloc[0]['模型']
        self.best_model = self.models[self.best_model_name]
        print(f"\n�?佳模�?: {self.best_model_name}")

    def hyperparameter_tuning(self, model_name='随机森林'):
        """
        对指定模型进行超参数调优

        参数:
        model_name: 要调优的模型名称
        """
        print(f"\n�? {model_name} 进行超参数调�?...")

        if model_name == '随机森林':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            model = RandomForestRegressor(random_state=42)
        elif model_name == '梯度提升':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10]
            }
            model = GradientBoostingRegressor(random_state=42)
        elif model_name == '支持向量�?':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': [0.001, 0.01, 0.1, 1],
                'kernel': ['rbf', 'linear', 'poly']
            }
            model = SVR()
        else:
            print(f"不支持对 {model_name} 进行自动调优")
            return

        # 网格搜索
        if model_name == '支持向量�?':
            grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
            grid_search.fit(self.X_train_scaled, self.y_train)
            y_pred = grid_search.predict(self.X_test_scaled)
        else:
            grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
            grid_search.fit(self.X_train, self.y_train)
            y_pred = grid_search.predict(self.X_test)

        # 更新模型
        self.models[f'{model_name}_优化'] = grid_search.best_estimator_

        # 计算性能
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)

        print(f"�?佳参�?: {grid_search.best_params_}")
        print(f"优化后RMSE: {rmse:.4f}")
        print(f"优化后R²: {r2:.4f}")

        return grid_search.best_estimator_

    def visualize_results(self):
        """
        可视化预测结�?
        """
        print("\n生成可视化图�?...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 模型性能对比
        ax1 = axes[0, 0]
        self.results_df.plot(x='模型', y=['RMSE', 'MAE'], kind='bar', ax=ax1)
        ax1.set_title('模型性能对比', fontsize=14, fontweight='bold')
        ax1.set_xlabel('模型')
        ax1.set_ylabel('误差�?')
        ax1.legend(['RMSE', 'MAE'])
        ax1.grid(True, alpha=0.3)

        # 2. R²分数对比
        ax2 = axes[0, 1]
        self.results_df.plot(x='模型', y='R²', kind='bar', ax=ax2, color='green')
        ax2.set_title('模型R²分数对比', fontsize=14, fontweight='bold')
        ax2.set_xlabel('模型')
        ax2.set_ylabel('R²分数')
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3)

        # 3. �?佳模型的预测vs实际
        ax3 = axes[1, 0]
        if self.best_model_name in ['支持向量�?', '神经网络']:
            y_pred_best = self.best_model.predict(self.X_test_scaled)
        else:
            y_pred_best = self.best_model.predict(self.X_test)

        ax3.scatter(self.y_test, y_pred_best, alpha=0.5)
        ax3.plot([self.y_test.min(), self.y_test.max()],
                 [self.y_test.min(), self.y_test.max()],
                 'r--', lw=2)
        ax3.set_xlabel('实际�?')
        ax3.set_ylabel('预测�?')
        ax3.set_title(f'�?佳模�?({self.best_model_name})预测结果', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # 4. 残差分布
        ax4 = axes[1, 1]
        residuals = self.y_test - y_pred_best
        ax4.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        ax4.set_xlabel('残差')
        ax4.set_ylabel('频数')
        ax4.set_title('残差分布', fontsize=14, fontweight='bold')
        ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('model_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("图表已保存为 'model_analysis.png'")

    def predict(self, H, S1, S2, model_name=None):
        """
        使用训练好的模型进行预测

        参数:
        H: 厚度
        S1: 面积1
        S2: 面积2
        model_name: 指定使用的模型，默认使用�?佳模�?
        """
        if model_name is None:
            model = self.best_model
            model_name = self.best_model_name
        else:
            if model_name not in self.models:
                raise ValueError(f"模型 '{model_name}' 不存在�?�可用模�?: {list(self.models.keys())}")
            model = self.models[model_name]

        # 准备输入数据
        X_new = np.array([[H, S1, S2]])

        # 根据模型类型决定是否�?要标准化
        if model_name in ['支持向量�?', '神经网络']:
            X_new_scaled = self.scaler.transform(X_new)
            prediction = model.predict(X_new_scaled)[0]
        else:
            prediction = model.predict(X_new)[0]

        print(f"\n使用模型: {model_name}")
        print(f"输入参数: H={H}, S1={S1}, S2={S2}")
        print(f"预测的最大力(Force): {prediction:.4f}")

        return prediction

    def batch_predict(self, data_df, model_name=None):
        """
        批量预测

        参数:
        data_df: 包含H, S1, S2列的DataFrame
        model_name: 指定使用的模�?
        """
        if model_name is None:
            model = self.best_model
            model_name = self.best_model_name
        else:
            model = self.models[model_name]

        X_new = data_df[['H', 'S1', 'S2']].values

        if model_name in ['支持向量�?', '神经网络']:
            X_new_scaled = self.scaler.transform(X_new)
            predictions = model.predict(X_new_scaled)
        else:
            predictions = model.predict(X_new)

        data_df['Predicted_Force'] = predictions

        print(f"\n批量预测完成（使用模�?: {model_name}�?")
        print(data_df)

        return data_df

    def save_model(self, filepath='best_model.pkl'):
        """
        保存�?佳模�?

        参数:
        filepath: 保存路径
        """
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'target_col': self.target_col
        }

        joblib.dump(model_data, filepath)
        print(f"\n模型已保存到 {filepath}")

    def load_model(self, filepath='best_model.pkl'):
        """
        加载保存的模�?

        参数:
        filepath: 模型文件路径
        """
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.scaler = model_data['scaler']
        self.feature_cols = model_data['feature_cols']
        self.target_col = model_data['target_col']
        print(f"\n模型已从 {filepath} 加载")
        print(f"模型类型: {self.best_model_name}")


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 1. 初始化预测器 - 修改这里的路�?
    predictor = ForcePredictor(r'shuju.xlsx')  # �? 使用您的实际文件路径

    # 2. 加载数据
    predictor.load_data(sheet_name=0)  # 如果数据在第�?个工作表

    # 3. 准备数据
    # 如果您的Excel列名不是 H, S1, S2, Force，请在这里修�?
    predictor.prepare_data(
        feature_cols=['H', 'S1', 'S2'],  # 自变量列�?
        target_col='Force',  # 因变量列�?
        test_size=0.2  # 20%作为测试�?
    )

    # 4. 训练多个模型并比�?
    predictor.train_models()

    # 5. (可�??) 对最佳模型进行超参数调优
    # predictor.hyperparameter_tuning('随机森林')

    # 6. 可视化结�?
    predictor.visualize_results()

    # 7. 使用模型进行预测
    # 单个预测示例
    force = predictor.predict(H=10.5, S1=25.3, S2=18.7)

    # 批量预测示例
    new_data = pd.DataFrame({
        'H': [10.5, 12.0, 9.8],
        'S1': [25.3, 28.1, 22.5],
        'S2': [18.7, 20.2, 17.3]
    })
    predictions = predictor.batch_predict(new_data)

    # 8. 保存模型
    predictor.save_model(r'force_prediction_model.pkl')

    # 9. 后续使用时可以直接加载模�?
    # new_predictor = ForcePredictor(r'shuju.xlsx')
    # new_predictor.load_model(r'force_prediction_model.pkl')
    # force = new_predictor.predict(H=11.0, S1=26.0, S2=19.0)