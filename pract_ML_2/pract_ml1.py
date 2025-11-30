import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, recall_score, precision_score, accuracy_score, f1_score

def load_and_split_data(filepath: str, target_column: str, test_size=0.2) -> tuple:
    """
     Загружает данные о дефектах из CSV-файла и делит их на обучающую и
    тестовую выборки.
     Аргументы:
     filepath (str): Путь к файлу CSV с данными.
     target_column (str): Название столбца целевой переменной.
     test_size (float): Размер тестовой выборки (доля от 0 до 1).
     Возвращает:
     tuple: Кортеж из четырех элементов:
     X_train (np.ndarray): Матрица признаков для обучения.
     X_test (np.ndarray): Матрица признаков для тестирования.
     y_train (np.ndarray): Вектор целевой переменной для обучения.
     y_test (np.ndarray): Вектор целевой переменной для
    тестирования.
     """
    data = pd.read_csv(filepath)
    X = data.drop(columns=[target_column]).to_numpy()
    y = data[target_column].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=1)
    return (X_train, X_test, y_train, y_test)

def preprocess_data(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> tuple:
    """
     Предобрабатывает данные для моделей машинного обучения.
     Аргументы:
     X_train (np.ndarray): Матрица признаков для обучения.
     X_test (np.ndarray): Матрица признаков для тестирования.
     y_train (np.ndarray): Вектор целевой переменной для обучения.
     y_test (np.ndarray): Вектор целевой переменной для тестирования.
     Возвращает:
     tuple: Кортеж из четырех элементов:
     X_train (np.ndarray): Обработанная матрица признаков для
    обучения.
     X_test (np.ndarray): Обработанная матрица признаков для
    тестирования.
     y_train (np.ndarray): Вектор целевой переменной для обучения
    (без изменений).
     y_test (np.ndarray): Вектор целевой переменной для
    тестирования (без изменений).
     """
    imputer = SimpleImputer()
    scaler = StandardScaler()
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return(X_train, X_test, y_train, y_test)

class LinearModel:
    """
     Класс для линейной регрессии с L1-регуляризацией (Lasso).
     """
    def __init__(self):
        self.model = LinearRegression()

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def calculate_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_squared_error(y_true, y_pred)

class PolynomialModel:
    def __init__(self,  degree: int):
        self.poly = PolynomialFeatures(degree=degree)
        self.model = LinearRegression()

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X_train = self.poly.fit_transform(X_train)
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test = self.poly.transform(X_test)
        return self.model.predict(X_test)

    def calculate_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_squared_error(y_true, y_pred)

class LogisticModel:
    def __init__(self):
        self.model = LogisticRegression()

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        dict1= {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'F1': f1
        }
        return dict1

class L1RegularizedLinearModel:
    def __init__(self, alpha: float):
        self.model = Lasso(alpha=alpha)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train,y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def calculate_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_squared_error(y_true, y_pred)

class L2RegularizedLinearModel:
    def __init__(self, alpha: float):
        self.model = Ridge(alpha=alpha)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def calculate_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_squared_error(y_true, y_pred)

# ИИ тесты
# ТЕСТОВЫЕ ФУНКЦИИ ДЛЯ ПРОВЕРКИ РЕГРЕССИИ
def test_house_price_regression():
    """Тестирование всех регрессионных моделей на данных о недвижимости"""
    print("=== ТЕСТ РЕГРЕССИИ НА ДАННЫХ О НЕДВИЖИМОСТИ ===")

    try:
        # Загрузка данных
        X_train, X_test, y_train, y_test = load_and_split_data(
            "house_price.csv", "Y house price of unit area", 0.2
        )
        print(f"Данные загружены: X_train {X_train.shape}, X_test {X_test.shape}")

        # Предобработка
        X_train, X_test, y_train, y_test = preprocess_data(X_train, X_test, y_train, y_test)
        print("Данные предобработаны")

        # Тестирование LinearModel
        print("\n1. LinearModel:")
        linear_model = LinearModel()
        linear_model.train(X_train, y_train)
        y_pred = linear_model.predict(X_test)
        mse = linear_model.calculate_mse(y_test, y_pred)
        print(f"   MSE: {mse:.2f}")

        # Тестирование PolynomialModel
        print("\n2. PolynomialModel (degree=2):")
        poly_model = PolynomialModel(degree=2)
        poly_model.train(X_train, y_train)
        y_pred = poly_model.predict(X_test)
        mse = poly_model.calculate_mse(y_test, y_pred)
        print(f"   MSE: {mse:.2f}")

        # Тестирование L1RegularizedLinearModel
        print("\n3. L1RegularizedLinearModel (alpha=0.1):")
        l1_model = L1RegularizedLinearModel(alpha=0.1)
        l1_model.train(X_train, y_train)
        y_pred = l1_model.predict(X_test)
        mse = l1_model.calculate_mse(y_test, y_pred)
        print(f"   MSE: {mse:.2f}")

        # Тестирование L2RegularizedLinearModel
        print("\n4. L2RegularizedLinearModel (alpha=0.1):")
        l2_model = L2RegularizedLinearModel(alpha=0.1)
        l2_model.train(X_train, y_train)
        y_pred = l2_model.predict(X_test)
        mse = l2_model.calculate_mse(y_test, y_pred)
        print(f"   MSE: {mse:.2f}")

        return True

    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False


def test_data_loading():
    """Проверка загрузки данных"""
    print("=== ПРОВЕРКА ЗАГРУЗКИ ДАННЫХ ===")

    try:
        # Тест регрессии
        X_train, X_test, y_train, y_test = load_and_split_data(
            "house_price.csv", "Y house price of unit area", 0.2
        )
        print(f"Регрессия:")
        print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
        print(f"  Типы: X_train - {type(X_train)}, y_train - {type(y_train)}")

        # Проверка что это numpy arrays
        assert isinstance(X_train, np.ndarray), "X_train не np.ndarray"
        assert isinstance(y_train, np.ndarray), "y_train не np.ndarray"
        print("  ✅ Типы данных корректны")

        return True

    except Exception as e:
        print(f"❌ Ошибка загрузки: {e}")
        return False


def test_preprocessing():
    """Проверка предобработки данных"""
    print("\n=== ПРОВЕРКА ПРЕДОБРАБОТКИ ===")

    try:
        # Загрузка данных
        X_train, X_test, y_train, y_test = load_and_split_data(
            "house_price.csv", "Y house price of unit area", 0.2
        )

        print(f"До предобработки:")
        print(f"  X_train mean: {np.mean(X_train):.2f}, std: {np.std(X_train):.2f}")

        # Предобработка
        X_train_proc, X_test_proc, y_train_proc, y_test_proc = preprocess_data(
            X_train, X_test, y_train, y_test
        )

        print(f"После предобработки:")
        print(f"  X_train mean: {np.mean(X_train_proc):.2f}, std: {np.std(X_train_proc):.2f}")
        print(f"  y_train не изменился: {np.array_equal(y_train, y_train_proc)}")

        return True

    except Exception as e:
        print(f"❌ Ошибка предобработки: {e}")
        return False


def test_all_models():
    """Полный тест всех моделей"""
    print("\n" + "=" * 50)
    print("ПОЛНЫЙ ТЕСТ ВСЕХ МОДЕЛЕЙ")
    print("=" * 50)

    tests_passed = 0
    total_tests = 3

    if test_data_loading():
        tests_passed += 1

    if test_preprocessing():
        tests_passed += 1

    if test_house_price_regression():
        tests_passed += 1

    print(f"\n📊 Результат: {tests_passed}/{total_tests} тестов пройдено")

    if tests_passed == total_tests:
        print("🎉 Все тесты пройдены успешно!")
    else:
        print("⚠️ Некоторые тесты не пройдены")


if __name__ == "__main__":
    test_all_models()