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
        鍒濆鍖栧姏鍊奸娴嬪櫒

        鍙傛暟:
        excel_path: Excel鏂囦欢璺緞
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
        浠嶦xcel鍔犺浇鏁版嵁

        鍙傛暟:
        sheet_name: 宸ヤ綔琛ㄥ悕绉版垨绱㈠紩锛岄粯璁や负绗竴涓伐浣滆〃
        """
        print("姝ｅ湪鍔犺浇鏁版嵁...")
        self.df = pd.read_excel(self.excel_path, sheet_name=sheet_name)
        print(f"鏁版嵁鍔犺浇鎴愬姛锛佸叡 {len(self.df)} 鏉¤褰?")
        print("\n鏁版嵁棰勮:")
        print(self.df.head())
        print("\n鏁版嵁缁熻淇℃伅:")
        print(self.df.describe())

        # 妫?鏌ョ己澶卞??
        if self.df.isnull().sum().sum() > 0:
            print("\n璀﹀憡锛氭暟鎹腑瀛樺湪缂哄け鍊?")
            print(self.df.isnull().sum())
            # 澶勭悊缂哄け鍊硷紙鍙?夛細鍒犻櫎鎴栧～鍏咃級
            self.df = self.df.dropna()
            print(f"鍒犻櫎缂哄け鍊煎悗鍓╀綑 {len(self.df)} 鏉¤褰?")

        return self.df

    def prepare_data(self, feature_cols=['H', 'S1', 'S2'], target_col='Force', test_size=0.2, random_state=42):
        """
        鍑嗗璁粌鏁版嵁

        鍙傛暟:
        feature_cols: 鐗瑰緛鍒楀悕鍒楄〃
        target_col: 鐩爣鍒楀悕
        test_size: 娴嬭瘯闆嗘瘮渚?
        random_state: 闅忔満绉嶅瓙
        """
        print("\n鍑嗗璁粌鏁版嵁...")

        # 妫?鏌ュ垪鍚嶆槸鍚﹀瓨鍦?
        for col in feature_cols + [target_col]:
            if col not in self.df.columns:
                raise ValueError(f"鍒? '{col}' 涓嶅瓨鍦ㄤ簬鏁版嵁涓?傚彲鐢ㄥ垪: {list(self.df.columns)}")

        # 鍒嗙鐗瑰緛鍜岀洰鏍?
        X = self.df[feature_cols].values
        y = self.df[target_col].values

        # 鍒掑垎璁粌闆嗗拰娴嬭瘯闆?
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 鐗瑰緛鏍囧噯鍖?
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        print(f"璁粌闆嗗ぇ灏?: {len(self.X_train)} 鏍锋湰")
        print(f"娴嬭瘯闆嗗ぇ灏?: {len(self.X_test)} 鏍锋湰")

        self.feature_cols = feature_cols
        self.target_col = target_col

    def train_models(self):
        """
        璁粌澶氱鏈哄櫒瀛︿範妯″瀷
        """
        print("\n寮?濮嬭缁冩ā鍨?...")

        # 瀹氫箟瑕佽缁冪殑妯″瀷
        models_to_train = {
            '绾挎?у洖褰?': LinearRegression(),
            '宀洖褰?': Ridge(alpha=1.0),
            'Lasso鍥炲綊': Lasso(alpha=0.1),
            '闅忔満妫灄': RandomForestRegressor(n_estimators=100, random_state=42),
            '姊害鎻愬崌': GradientBoostingRegressor(n_estimators=100, random_state=42),
            '鏀寔鍚戦噺鏈?': SVR(kernel='rbf', C=100, gamma=0.001),
            '绁炵粡缃戠粶': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
        }

        results = []

        for name, model in models_to_train.items():
            print(f"\n璁粌 {name}...")

            # 璁粌妯″瀷
            if name in ['鏀寔鍚戦噺鏈?', '绁炵粡缃戠粶']:
                # 杩欎簺妯″瀷闇?瑕佹爣鍑嗗寲鐨勬暟鎹?
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
            else:
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)

            # 璁＄畻璇勪及鎸囨爣
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)

            # 浜ゅ弶楠岃瘉
            if name in ['鏀寔鍚戦噺鏈?', '绁炵粡缃戠粶']:
                cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5,
                                            scoring='neg_mean_squared_error')
            else:
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5,
                                            scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores.mean())

            self.models[name] = model

            results.append({
                '妯″瀷': name,
                'RMSE': rmse,
                'MAE': mae,
                'R虏': r2,
                'CV_RMSE': cv_rmse
            })

            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  R虏: {r2:.4f}")
            print(f"  浜ゅ弶楠岃瘉RMSE: {cv_rmse:.4f}")

        # 鍒涘缓缁撴灉DataFrame
        self.results_df = pd.DataFrame(results)
        self.results_df = self.results_df.sort_values('RMSE')

        print("\n" + "=" * 50)
        print("妯″瀷鎬ц兘瀵规瘮锛堟寜RMSE鎺掑簭锛?:")
        print(self.results_df.to_string(index=False))

        # 閫夋嫨鏈?浣虫ā鍨?
        self.best_model_name = self.results_df.iloc[0]['妯″瀷']
        self.best_model = self.models[self.best_model_name]
        print(f"\n鏈?浣虫ā鍨?: {self.best_model_name}")

    def hyperparameter_tuning(self, model_name='闅忔満妫灄'):
        """
        瀵规寚瀹氭ā鍨嬭繘琛岃秴鍙傛暟璋冧紭

        鍙傛暟:
        model_name: 瑕佽皟浼樼殑妯″瀷鍚嶇О
        """
        print(f"\n瀵? {model_name} 杩涜瓒呭弬鏁拌皟浼?...")

        if model_name == '闅忔満妫灄':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            model = RandomForestRegressor(random_state=42)
        elif model_name == '姊害鎻愬崌':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10]
            }
            model = GradientBoostingRegressor(random_state=42)
        elif model_name == '鏀寔鍚戦噺鏈?':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': [0.001, 0.01, 0.1, 1],
                'kernel': ['rbf', 'linear', 'poly']
            }
            model = SVR()
        else:
            print(f"涓嶆敮鎸佸 {model_name} 杩涜鑷姩璋冧紭")
            return

        # 缃戞牸鎼滅储
        if model_name == '鏀寔鍚戦噺鏈?':
            grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
            grid_search.fit(self.X_train_scaled, self.y_train)
            y_pred = grid_search.predict(self.X_test_scaled)
        else:
            grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
            grid_search.fit(self.X_train, self.y_train)
            y_pred = grid_search.predict(self.X_test)

        # 鏇存柊妯″瀷
        self.models[f'{model_name}_浼樺寲'] = grid_search.best_estimator_

        # 璁＄畻鎬ц兘
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)

        print(f"鏈?浣冲弬鏁?: {grid_search.best_params_}")
        print(f"浼樺寲鍚嶳MSE: {rmse:.4f}")
        print(f"浼樺寲鍚嶳虏: {r2:.4f}")

        return grid_search.best_estimator_

    def visualize_results(self):
        """
        鍙鍖栭娴嬬粨鏋?
        """
        print("\n鐢熸垚鍙鍖栧浘琛?...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 妯″瀷鎬ц兘瀵规瘮
        ax1 = axes[0, 0]
        self.results_df.plot(x='妯″瀷', y=['RMSE', 'MAE'], kind='bar', ax=ax1)
        ax1.set_title('妯″瀷鎬ц兘瀵规瘮', fontsize=14, fontweight='bold')
        ax1.set_xlabel('妯″瀷')
        ax1.set_ylabel('璇樊鍊?')
        ax1.legend(['RMSE', 'MAE'])
        ax1.grid(True, alpha=0.3)

        # 2. R虏鍒嗘暟瀵规瘮
        ax2 = axes[0, 1]
        self.results_df.plot(x='妯″瀷', y='R虏', kind='bar', ax=ax2, color='green')
        ax2.set_title('妯″瀷R虏鍒嗘暟瀵规瘮', fontsize=14, fontweight='bold')
        ax2.set_xlabel('妯″瀷')
        ax2.set_ylabel('R虏鍒嗘暟')
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3)

        # 3. 鏈?浣虫ā鍨嬬殑棰勬祴vs瀹為檯
        ax3 = axes[1, 0]
        if self.best_model_name in ['鏀寔鍚戦噺鏈?', '绁炵粡缃戠粶']:
            y_pred_best = self.best_model.predict(self.X_test_scaled)
        else:
            y_pred_best = self.best_model.predict(self.X_test)

        ax3.scatter(self.y_test, y_pred_best, alpha=0.5)
        ax3.plot([self.y_test.min(), self.y_test.max()],
                 [self.y_test.min(), self.y_test.max()],
                 'r--', lw=2)
        ax3.set_xlabel('瀹為檯鍊?')
        ax3.set_ylabel('棰勬祴鍊?')
        ax3.set_title(f'鏈?浣虫ā鍨?({self.best_model_name})棰勬祴缁撴灉', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # 4. 娈嬪樊鍒嗗竷
        ax4 = axes[1, 1]
        residuals = self.y_test - y_pred_best
        ax4.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        ax4.set_xlabel('娈嬪樊')
        ax4.set_ylabel('棰戞暟')
        ax4.set_title('娈嬪樊鍒嗗竷', fontsize=14, fontweight='bold')
        ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('model_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("鍥捐〃宸蹭繚瀛樹负 'model_analysis.png'")

    def predict(self, H, S1, S2, model_name=None):
        """
        浣跨敤璁粌濂界殑妯″瀷杩涜棰勬祴

        鍙傛暟:
        H: 鍘氬害
        S1: 闈㈢Н1
        S2: 闈㈢Н2
        model_name: 鎸囧畾浣跨敤鐨勬ā鍨嬶紝榛樿浣跨敤鏈?浣虫ā鍨?
        """
        if model_name is None:
            model = self.best_model
            model_name = self.best_model_name
        else:
            if model_name not in self.models:
                raise ValueError(f"妯″瀷 '{model_name}' 涓嶅瓨鍦ㄣ?傚彲鐢ㄦā鍨?: {list(self.models.keys())}")
            model = self.models[model_name]

        # 鍑嗗杈撳叆鏁版嵁
        X_new = np.array([[H, S1, S2]])

        # 鏍规嵁妯″瀷绫诲瀷鍐冲畾鏄惁闇?瑕佹爣鍑嗗寲
        if model_name in ['鏀寔鍚戦噺鏈?', '绁炵粡缃戠粶']:
            X_new_scaled = self.scaler.transform(X_new)
            prediction = model.predict(X_new_scaled)[0]
        else:
            prediction = model.predict(X_new)[0]

        print(f"\n浣跨敤妯″瀷: {model_name}")
        print(f"杈撳叆鍙傛暟: H={H}, S1={S1}, S2={S2}")
        print(f"棰勬祴鐨勬渶澶у姏(Force): {prediction:.4f}")

        return prediction

    def batch_predict(self, data_df, model_name=None):
        """
        鎵归噺棰勬祴

        鍙傛暟:
        data_df: 鍖呭惈H, S1, S2鍒楃殑DataFrame
        model_name: 鎸囧畾浣跨敤鐨勬ā鍨?
        """
        if model_name is None:
            model = self.best_model
            model_name = self.best_model_name
        else:
            model = self.models[model_name]

        X_new = data_df[['H', 'S1', 'S2']].values

        if model_name in ['鏀寔鍚戦噺鏈?', '绁炵粡缃戠粶']:
            X_new_scaled = self.scaler.transform(X_new)
            predictions = model.predict(X_new_scaled)
        else:
            predictions = model.predict(X_new)

        data_df['Predicted_Force'] = predictions

        print(f"\n鎵归噺棰勬祴瀹屾垚锛堜娇鐢ㄦā鍨?: {model_name}锛?")
        print(data_df)

        return data_df

    def save_model(self, filepath='best_model.pkl'):
        """
        淇濆瓨鏈?浣虫ā鍨?

        鍙傛暟:
        filepath: 淇濆瓨璺緞
        """
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'target_col': self.target_col
        }

        joblib.dump(model_data, filepath)
        print(f"\n妯″瀷宸蹭繚瀛樺埌 {filepath}")

    def load_model(self, filepath='best_model.pkl'):
        """
        鍔犺浇淇濆瓨鐨勬ā鍨?

        鍙傛暟:
        filepath: 妯″瀷鏂囦欢璺緞
        """
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.scaler = model_data['scaler']
        self.feature_cols = model_data['feature_cols']
        self.target_col = model_data['target_col']
        print(f"\n妯″瀷宸蹭粠 {filepath} 鍔犺浇")
        print(f"妯″瀷绫诲瀷: {self.best_model_name}")


# ==================== 浣跨敤绀轰緥 ====================

if __name__ == "__main__":
    # 1. 鍒濆鍖栭娴嬪櫒 - 淇敼杩欓噷鐨勮矾寰?
    predictor = ForcePredictor(r'shuju.xlsx')  # 鉁? 浣跨敤鎮ㄧ殑瀹為檯鏂囦欢璺緞

    # 2. 鍔犺浇鏁版嵁
    predictor.load_data(sheet_name=0)  # 濡傛灉鏁版嵁鍦ㄧ涓?涓伐浣滆〃

    # 3. 鍑嗗鏁版嵁
    # 濡傛灉鎮ㄧ殑Excel鍒楀悕涓嶆槸 H, S1, S2, Force锛岃鍦ㄨ繖閲屼慨鏀?
    predictor.prepare_data(
        feature_cols=['H', 'S1', 'S2'],  # 鑷彉閲忓垪鍚?
        target_col='Force',  # 鍥犲彉閲忓垪鍚?
        test_size=0.2  # 20%浣滀负娴嬭瘯闆?
    )

    # 4. 璁粌澶氫釜妯″瀷骞舵瘮杈?
    predictor.train_models()

    # 5. (鍙??) 瀵规渶浣虫ā鍨嬭繘琛岃秴鍙傛暟璋冧紭
    # predictor.hyperparameter_tuning('闅忔満妫灄')

    # 6. 鍙鍖栫粨鏋?
    predictor.visualize_results()

    # 7. 浣跨敤妯″瀷杩涜棰勬祴
    # 鍗曚釜棰勬祴绀轰緥
    force = predictor.predict(H=10.5, S1=25.3, S2=18.7)

    # 鎵归噺棰勬祴绀轰緥
    new_data = pd.DataFrame({
        'H': [10.5, 12.0, 9.8],
        'S1': [25.3, 28.1, 22.5],
        'S2': [18.7, 20.2, 17.3]
    })
    predictions = predictor.batch_predict(new_data)

    # 8. 淇濆瓨妯″瀷
    predictor.save_model(r'force_prediction_model.pkl')

    # 9. 鍚庣画浣跨敤鏃跺彲浠ョ洿鎺ュ姞杞芥ā鍨?
    # new_predictor = ForcePredictor(r'shuju.xlsx')
    # new_predictor.load_model(r'force_prediction_model.pkl')
    # force = new_predictor.predict(H=11.0, S1=26.0, S2=19.0)