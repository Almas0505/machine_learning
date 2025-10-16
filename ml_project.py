# 🚀 Мой первый ML проект: Предсказание цен на дома
## Сравнение sklearn, XGBoost и LightGBM

"""
ЗАДАЧА: Предсказать цену дома по его характеристикам

ЧТО МЫ БУДЕМ ДЕЛАТЬ:
1. Загрузим данные о домах
2. Изучим данные
3. Подготовим данные
4. Обучим 3 модели (sklearn, XGBoost, LightGBM)
5. Сравним результаты
6. Выберем лучшую модель

"""

# ============================================================================
# ШАГ 1: ИМПОРТ БИБЛИОТЕК
# ============================================================================
print("📦 Шаг 1: Импортируем библиотеки...")

# Базовые библиотеки для работы с данными
import pandas as pd              # Работа с таблицами (как Excel)
import numpy as np               # Математика и массивы
import matplotlib.pyplot as plt  # Графики
import seaborn as sns           # Красивые графики
import warnings
warnings.filterwarnings('ignore')  # Убираем предупреждения

# Библиотеки машинного обучения
from sklearn.model_selection import train_test_split  # Разделение данных
from sklearn.preprocessing import StandardScaler      # Нормализация
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Модели
from sklearn.ensemble import RandomForestRegressor    # sklearn
import xgboost as xgb                                # XGBoost
import lightgbm as lgb                               # LightGBM

print("✅ Все библиотеки загружены!\n")

# ============================================================================
# ШАГ 2: ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("📊 Шаг 2: Загружаем данные о домах...")

# Используем встроенный датасет sklearn
from sklearn.datasets import fetch_california_housing

# Загружаем данные
data = fetch_california_housing()

# Создаём DataFrame (таблицу)
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target  # Добавляем цены (это то, что мы будем предсказывать)

print(f"✅ Данные загружены! Размер: {df.shape[0]} домов, {df.shape[1]} характеристик")
print(f"\nПервые 5 домов:")
print(df.head())
print("\n")

# Описание признаков
print("📋 Описание признаков:")
print("-" * 60)
print("MedInc      - Средний доход в районе")
print("HouseAge    - Средний возраст домов в районе")
print("AveRooms    - Среднее количество комнат")
print("AveBedrms   - Среднее количество спален")
print("Population  - Население района")
print("AveOccup    - Среднее количество жителей в доме")
print("Latitude    - Широта")
print("Longitude   - Долгота")
print("Price       - Цена дома (в $100,000) ← ЭТО МЫ ПРЕДСКАЗЫВАЕМ")
print("-" * 60)
print("\n")

# ============================================================================
# ШАГ 3: ИССЛЕДОВАНИЕ ДАННЫХ (EDA)
# ============================================================================
print("🔍 Шаг 3: Изучаем данные...")

# Базовая статистика
print("\n📈 Статистика по данным:")
print(df.describe())

# Проверяем пропущенные значения
print("\n❓ Есть ли пропущенные значения?")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✅ Отлично! Пропущенных значений нет!")
else:
    print(missing[missing > 0])

# Статистика по целевой переменной
print("\n💰 Статистика по ценам домов:")
print(f"Минимальная цена: ${df['Price'].min() * 100000:,.0f}")
print(f"Средняя цена:     ${df['Price'].mean() * 100000:,.0f}")
print(f"Максимальная цена: ${df['Price'].max() * 100000:,.0f}")
print("\n")

# ============================================================================
# ВИЗУАЛИЗАЦИЯ ДАННЫХ
# ============================================================================
print("📊 Создаём графики...")

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# График 1: Распределение цен
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Гистограмма цен
axes[0, 0].hist(df['Price'], bins=50, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Распределение цен домов', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Цена (в $100,000)')
axes[0, 0].set_ylabel('Количество домов')

# Зависимость цены от дохода в районе
axes[0, 1].scatter(df['MedInc'], df['Price'], alpha=0.5, color='coral')
axes[0, 1].set_title('Цена vs Доход в районе', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Средний доход')
axes[0, 1].set_ylabel('Цена')

# Зависимость цены от возраста дома
axes[1, 0].scatter(df['HouseAge'], df['Price'], alpha=0.5, color='lightgreen')
axes[1, 0].set_title('Цена vs Возраст дома', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Возраст дома')
axes[1, 0].set_ylabel('Цена')

# Корреляция признаков
correlation = df.corr()['Price'].sort_values(ascending=False)
axes[1, 1].barh(correlation.index[1:], correlation.values[1:], color='mediumpurple')
axes[1, 1].set_title('Корреляция признаков с ценой', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Корреляция')

plt.tight_layout()
plt.savefig('data_analysis.png', dpi=300, bbox_inches='tight')
print("✅ График сохранён: data_analysis.png")
plt.close()

print("\n💡 Что мы узнали из графиков:")
print("   - Больше всего на цену влияет средний доход в районе")
print("   - Возраст дома тоже важен, но меньше")
print("   - Цены распределены неравномерно (есть выбросы)")
print("\n")

# ============================================================================
# ШАГ 4: ПОДГОТОВКА ДАННЫХ
# ============================================================================
print("🔧 Шаг 4: Подготавливаем данные для обучения...")

# Разделяем на признаки (X) и цель (y)
X = df.drop('Price', axis=1)  # Все столбцы кроме Price
y = df['Price']               # Только Price

print(f"✅ Признаков (X): {X.shape[1]}")
print(f"✅ Целевая переменная (y): {y.shape[0]} значений")

# Разделяем на train (80%) и test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% на тест
    random_state=42     # Для воспроизводимости результатов
)

print(f"\n📚 Обучающая выборка: {X_train.shape[0]} домов")
print(f"📝 Тестовая выборка:  {X_test.shape[0]} домов")

# Нормализация данных (важно для некоторых алгоритмов)
# Приводим все признаки к одному масштабу
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✅ Данные нормализованы (масштабированы)")
print("   Теперь все признаки имеют mean=0 и std=1")
print("\n")

# ============================================================================
# ШАГ 5: ОБУЧЕНИЕ МОДЕЛЕЙ
# ============================================================================
print("=" * 80)
print("🎓 ШАГ 5: ОБУЧАЕМ МОДЕЛИ")
print("=" * 80)
print("\nМы обучим 3 модели и сравним их результаты:\n")

# Словарь для хранения результатов
results = {}

# ----------------------------------------------------------------------------
# МОДЕЛЬ 1: SKLEARN Random Forest
# ----------------------------------------------------------------------------
print("-" * 80)
print("🌲 МОДЕЛЬ 1: Sklearn Random Forest")
print("-" * 80)

print("📖 Что это такое:")
print("   Random Forest = 'Случайный лес' - это ансамбль из множества деревьев")
print("   решений. Каждое дерево делает предсказание, потом берётся среднее.")
print("   Хорошо работает 'из коробки', устойчив к переобучению.\n")

print("🎓 Начинаем обучение...")
sklearn_model = RandomForestRegressor(
    n_estimators=100,      # Количество деревьев в лесу
    max_depth=15,          # Максимальная глубина каждого дерева
    min_samples_split=5,   # Минимум примеров для разделения узла
    random_state=42,
    n_jobs=-1              # Использовать все ядра процессора
)

# Обучаем модель
sklearn_model.fit(X_train, y_train)
print("✅ Обучение завершено!")

# Делаем предсказания
y_pred_sklearn = sklearn_model.predict(X_test)

# Оцениваем качество
rmse_sklearn = np.sqrt(mean_squared_error(y_test, y_pred_sklearn))
mae_sklearn = mean_absolute_error(y_test, y_pred_sklearn)
r2_sklearn = r2_score(y_test, y_pred_sklearn)

print("\n📊 РЕЗУЛЬТАТЫ:")
print(f"   RMSE (корень из средней квадратичной ошибки): {rmse_sklearn:.4f}")
print(f"   MAE  (средняя абсолютная ошибка):            {mae_sklearn:.4f}")
print(f"   R²   (коэффициент детерминации):             {r2_sklearn:.4f}")
print("\n💡 Что означают метрики:")
print(f"   - RMSE {rmse_sklearn:.4f} означает, что в среднем мы ошибаемся на ${rmse_sklearn*100000:,.0f}")
print(f"   - R² {r2_sklearn:.4f} означает, что модель объясняет {r2_sklearn*100:.1f}% вариации цен")
print(f"   - Чем ближе R² к 1.0, тем лучше!")

results['sklearn'] = {
    'model': sklearn_model,
    'predictions': y_pred_sklearn,
    'rmse': rmse_sklearn,
    'mae': mae_sklearn,
    'r2': r2_sklearn
}

print("\n")

# ----------------------------------------------------------------------------
# МОДЕЛЬ 2: XGBOOST
# ----------------------------------------------------------------------------
print("-" * 80)
print("⚡ МОДЕЛЬ 2: XGBoost (Extreme Gradient Boosting)")
print("-" * 80)

print("📖 Что это такое:")
print("   XGBoost - это градиентный бустинг. Деревья обучаются последовательно,")
print("   каждое следующее дерево исправляет ошибки предыдущего.")
print("   Очень мощный алгоритм, часто побеждает в соревнованиях!\n")

print("🎓 Начинаем обучение...")
xgb_model = xgb.XGBRegressor(
    n_estimators=100,       # Количество деревьев
    max_depth=6,            # Глубина деревьев
    learning_rate=0.1,      # Скорость обучения (насколько быстро учимся)
    subsample=0.8,          # Используем 80% данных для каждого дерева
    colsample_bytree=0.8,   # Используем 80% признаков для каждого дерева
    random_state=42,
    n_jobs=-1
)

# Обучаем
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],  # Следим за качеством на тесте
    verbose=False                  # Не выводим логи
)
print("✅ Обучение завершено!")

# Предсказания
y_pred_xgb = xgb_model.predict(X_test)

# Метрики
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print("\n📊 РЕЗУЛЬТАТЫ:")
print(f"   RMSE: {rmse_xgb:.4f}")
print(f"   MAE:  {mae_xgb:.4f}")
print(f"   R²:   {r2_xgb:.4f}")
print(f"\n💡 В среднем ошибаемся на ${rmse_xgb*100000:,.0f}")
print(f"   Модель объясняет {r2_xgb*100:.1f}% вариации цен")

results['xgboost'] = {
    'model': xgb_model,
    'predictions': y_pred_xgb,
    'rmse': rmse_xgb,
    'mae': mae_xgb,
    'r2': r2_xgb
}

print("\n")

# ----------------------------------------------------------------------------
# МОДЕЛЬ 3: LIGHTGBM
# ----------------------------------------------------------------------------
print("-" * 80)
print("🚀 МОДЕЛЬ 3: LightGBM (Light Gradient Boosting Machine)")
print("-" * 80)

print("📖 Что это такое:")
print("   LightGBM от Microsoft - самый БЫСТРЫЙ градиентный бустинг.")
print("   Использует хитрую технику построения деревьев (leaf-wise).")
print("   Отлично подходит для больших данных!\n")

print("🎓 Начинаем обучение...")
lgb_model = lgb.LGBMRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    num_leaves=31,          # Максимум листьев в дереве
    feature_fraction=0.8,   # Доля признаков для каждого дерева
    bagging_fraction=0.8,   # Доля данных для каждого дерева
    bagging_freq=5,         # Частота бэггинга
    random_state=42,
    n_jobs=-1,
    verbose=-1              # Убираем вывод
)

# Обучаем
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
)
print("✅ Обучение завершено!")

# Предсказания
y_pred_lgb = lgb_model.predict(X_test)

# Метрики
rmse_lgb = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
mae_lgb = mean_absolute_error(y_test, y_pred_lgb)
r2_lgb = r2_score(y_test, y_pred_lgb)

print("\n📊 РЕЗУЛЬТАТЫ:")
print(f"   RMSE: {rmse_lgb:.4f}")
print(f"   MAE:  {mae_lgb:.4f}")
print(f"   R²:   {r2_lgb:.4f}")
print(f"\n💡 В среднем ошибаемся на ${rmse_lgb*100000:,.0f}")
print(f"   Модель объясняет {r2_lgb*100:.1f}% вариации цен")

results['lightgbm'] = {
    'model': lgb_model,
    'predictions': y_pred_lgb,
    'rmse': rmse_lgb,
    'mae': mae_lgb,
    'r2': r2_lgb
}

print("\n")

# ============================================================================
# ШАГ 6: СРАВНЕНИЕ МОДЕЛЕЙ
# ============================================================================
print("=" * 80)
print("📊 ШАГ 6: СРАВНИВАЕМ РЕЗУЛЬТАТЫ ВСЕХ МОДЕЛЕЙ")
print("=" * 80)

# Создаём таблицу сравнения
comparison_df = pd.DataFrame({
    'Модель': ['sklearn RF', 'XGBoost', 'LightGBM'],
    'RMSE': [results['sklearn']['rmse'], results['xgboost']['rmse'], results['lightgbm']['rmse']],
    'MAE': [results['sklearn']['mae'], results['xgboost']['mae'], results['lightgbm']['mae']],
    'R²': [results['sklearn']['r2'], results['xgboost']['r2'], results['lightgbm']['r2']],
})

print("\n📋 ТАБЛИЦА РЕЗУЛЬТАТОВ:")
print("=" * 80)
print(comparison_df.to_string(index=False))
print("=" * 80)

# Находим лучшую модель
best_model_name = comparison_df.loc[comparison_df['R²'].idxmax(), 'Модель']
best_r2 = comparison_df['R²'].max()

print(f"\n🏆 ПОБЕДИТЕЛЬ: {best_model_name}")
print(f"   С показателем R² = {best_r2:.4f}")
print("\n💡 Интерпретация:")
if best_r2 >= 0.85:
    print("   ⭐⭐⭐ ОТЛИЧНО! Модель работает великолепно!")
elif best_r2 >= 0.75:
    print("   ⭐⭐ ХОРОШО! Модель работает хорошо!")
else:
    print("   ⭐ НЕПЛОХО, но есть куда расти.")

# Визуализация сравнения
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# График 1: Сравнение RMSE
axes[0].bar(comparison_df['Модель'], comparison_df['RMSE'], 
            color=['skyblue', 'lightcoral', 'lightgreen'])
axes[0].set_title('Сравнение RMSE (меньше = лучше)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('RMSE')
axes[0].set_ylim(0, comparison_df['RMSE'].max() * 1.2)
for i, v in enumerate(comparison_df['RMSE']):
    axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')

# График 2: Сравнение MAE
axes[1].bar(comparison_df['Модель'], comparison_df['MAE'], 
            color=['skyblue', 'lightcoral', 'lightgreen'])
axes[1].set_title('Сравнение MAE (меньше = лучше)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('MAE')
axes[1].set_ylim(0, comparison_df['MAE'].max() * 1.2)
for i, v in enumerate(comparison_df['MAE']):
    axes[1].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')

# График 3: Сравнение R²
axes[2].bar(comparison_df['Модель'], comparison_df['R²'], 
            color=['skyblue', 'lightcoral', 'lightgreen'])
axes[2].set_title('Сравнение R² (больше = лучше)', fontsize=14, fontweight='bold')
axes[2].set_ylabel('R² Score')
axes[2].set_ylim(0, 1)
axes[2].axhline(y=0.8, color='red', linestyle='--', label='Хороший результат')
for i, v in enumerate(comparison_df['R²']):
    axes[2].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
axes[2].legend()

plt.tight_layout()
plt.savefig('models_comparison.png', dpi=300, bbox_inches='tight')
print("\n✅ График сравнения сохранён: models_comparison.png")
plt.close()

# ============================================================================
# ШАГ 7: ВАЖНОСТЬ ПРИЗНАКОВ
# ============================================================================
print("\n" + "=" * 80)
print("🔍 ШАГ 7: ВАЖНОСТЬ ПРИЗНАКОВ")
print("=" * 80)
print("\nКакие характеристики домов больше всего влияют на цену?\n")

# Для лучшей модели (берём XGBoost как пример)
best_model = results['xgboost']['model']
feature_importance = best_model.feature_importances_
feature_names = X.columns

# Сортируем по важности
importance_df = pd.DataFrame({
    'Признак': feature_names,
    'Важность': feature_importance
}).sort_values('Важность', ascending=False)

print("📊 ТОП-5 самых важных признаков:")
print("-" * 80)
for idx, row in importance_df.head(5).iterrows():
    print(f"   {row['Признак']:15s} → {row['Важность']:.4f}")
print("-" * 80)

# График важности признаков
plt.figure(figsize=(10, 6))
plt.barh(importance_df['Признак'], importance_df['Важность'], color='steelblue')
plt.xlabel('Важность', fontsize=12)
plt.title('Важность признаков (XGBoost)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()  # Переворачиваем, чтобы самый важный был сверху
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✅ График важности сохранён: feature_importance.png")
plt.close()

# ============================================================================
# ШАГ 8: ПРЕДСКАЗАНИЕ ДЛЯ НОВОГО ДОМА
# ============================================================================
print("\n" + "=" * 80)
print("🏠 ШАГ 8: ПРЕДСКАЗАНИЕ ДЛЯ НОВОГО ДОМА")
print("=" * 80)

# Создаём данные нового дома
new_house = pd.DataFrame({
    'MedInc': [5.0],        # Средний доход в районе
    'HouseAge': [30.0],     # Возраст дома
    'AveRooms': [6.0],      # Среднее количество комнат
    'AveBedrms': [1.2],     # Среднее количество спален
    'Population': [1500.0], # Население района
    'AveOccup': [3.0],      # Среднее количество жителей
    'Latitude': [37.88],    # Широта
    'Longitude': [-122.23]  # Долгота
})

print("\n🏡 Характеристики нового дома:")
print("-" * 80)
print(f"   Средний доход в районе:    ${new_house['MedInc'].values[0] * 10000:,.0f}")
print(f"   Возраст дома:              {new_house['HouseAge'].values[0]:.0f} лет")
print(f"   Среднее кол-во комнат:     {new_house['AveRooms'].values[0]:.1f}")
print(f"   Население района:          {new_house['Population'].values[0]:.0f} человек")
print(f"   Местоположение:            ({new_house['Latitude'].values[0]}, {new_house['Longitude'].values[0]})")
print("-" * 80)

# Делаем предсказания всеми моделями
print("\n🔮 ПРЕДСКАЗАНИЯ:")
print("-" * 80)

pred_sklearn = results['sklearn']['model'].predict(new_house)[0]
pred_xgb = results['xgboost']['model'].predict(new_house)[0]
pred_lgb = results['lightgbm']['model'].predict(new_house)[0]

print(f"   sklearn Random Forest: ${pred_sklearn * 100000:,.0f}")
print(f"   XGBoost:              ${pred_xgb * 100000:,.0f}")
print(f"   LightGBM:             ${pred_lgb * 100000:,.0f}")

# Средняя оценка
avg_prediction = (pred_sklearn + pred_xgb + pred_lgb) / 3
print("-" * 80)
print(f"   📊 СРЕДНЯЯ ОЦЕНКА:     ${avg_prediction * 100000:,.0f}")
print("-" * 80)

# Диапазон цен
min_pred = min(pred_sklearn, pred_xgb, pred_lgb)
max_pred = max(pred_sklearn, pred_xgb, pred_lgb)
print(f"\n💡 Диапазон цен: ${min_pred * 100000:,.0f} - ${max_pred * 100000:,.0f}")
print(f"   (разброс всего {(max_pred - min_pred) * 100000:,.0f})")

# ============================================================================
# ШАГ 9: АНАЛИЗ ОШИБОК
# ============================================================================
print("\n" + "=" * 80)
print("📉 ШАГ 9: АНАЛИЗ ОШИБОК МОДЕЛИ")
print("=" * 80)

# Берём лучшую модель (XGBoost)
predictions = results['xgboost']['predictions']
errors = y_test - predictions
abs_errors = np.abs(errors)

print(f"\n📊 Статистика ошибок (XGBoost):")
print("-" * 80)
print(f"   Средняя ошибка:        ${np.mean(errors) * 100000:,.0f}")
print(f"   Средняя абс. ошибка:   ${np.mean(abs_errors) * 100000:,.0f}")
print(f"   Максимальная ошибка:   ${np.max(abs_errors) * 100000:,.0f}")
print(f"   Минимальная ошибка:    ${np.min(abs_errors) * 100000:,.0f}")
print("-" * 80)

# График реальных vs предсказанных цен
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# График 1: Реальная vs Предсказанная цена
axes[0].scatter(y_test, predictions, alpha=0.5, color='blue')
axes[0].plot([y_test.min(), y_test.max()], 
             [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Идеальная линия')
axes[0].set_xlabel('Реальная цена', fontsize=12)
axes[0].set_ylabel('Предсказанная цена', fontsize=12)
axes[0].set_title('Реальная vs Предсказанная цена (XGBoost)', 
                  fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# График 2: Распределение ошибок
axes[1].hist(errors, bins=50, color='coral', edgecolor='black')
axes[1].axvline(x=0, color='red', linestyle='--', lw=2, label='Нет ошибки')
axes[1].set_xlabel('Ошибка предсказания', fontsize=12)
axes[1].set_ylabel('Количество', fontsize=12)
axes[1].set_title('Распределение ошибок', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('error_analysis.png', dpi=300, bbox_inches='tight')
print("\n✅ График ошибок сохранён: error_analysis.png")
plt.close()

# ============================================================================
# ФИНАЛЬНЫЙ ОТЧЁТ
# ============================================================================
print("\n\n" + "=" * 80)
print("🎉 ПРОЕКТ ЗАВЕРШЁН!")
print("=" * 80)

print("\n📋 ЧТО МЫ СДЕЛАЛИ:")
print("-" * 80)
print("   ✅ Загрузили данные о 20,640 домах")
print("   ✅ Изучили данные и визуализировали")
print("   ✅ Подготовили данные для обучения")
print("   ✅ Обучили 3 модели: sklearn, XGBoost, LightGBM")
print("   ✅ Сравнили результаты")
print("   ✅ Проанализировали важность признаков")
print("   ✅ Сделали предсказание для нового дома")
print("   ✅ Проанализировали ошибки")
print("-" * 80)

print("\n📊 ИТОГОВЫЕ РЕЗУЛЬТАТЫ:")
print("-" * 80)
print(comparison_df.to_string(index=False))
print("-" * 80)

print(f"\n🏆 Лучшая модель: {best_model_name} (R² = {best_r2:.4f})")

print("\n📁 СОЗДАННЫЕ ФАЙЛЫ:")
print("-" * 80)
print("   📊 data_analysis.png      - Анализ данных")
print("   📊 models_comparison.png  - Сравнение моделей")
print("   📊 feature_importance.png - Важность признаков")
print("   📊 error_analysis.png     - Анализ ошибок")
print("-" * 80)

print("\n💡 ЧТО ВЫ УЗНАЛИ:")
print("-" * 80)
print("   1️⃣  Как загружать и изучать данные")
print("   2️⃣  Как подготавливать данные для ML")
print("   3️⃣  Как обучать модели sklearn, XGBoost, LightGBM")
print("   4️⃣  Как сравнивать модели по метрикам")
print("   5️⃣  Как интерпретировать результаты")
print("   6️⃣  Как делать предсказания для новых данных")
print("-" * 80)

print("\n🚀 СЛЕДУЮЩИЕ ШАГИ:")
print("-" * 80)
print("   1. Попробуйте изменить параметры моделей")
print("   2. Добавьте новые признаки (feature engineering)")
print("   3. Попробуйте другие алгоритмы")
print("   4. Настройте гиперпараметры (Grid Search)")
print("   5. Создайте свой собственный проект!")
print("-" * 80)

print("\n🎓 ПОЗДРАВЛЯЮ! Вы создали свой первый ML проект!")
print("=" * 80)
print("\n")

# ============================================================================
# ДОПОЛНИТЕЛЬНО: Сохранение лучшей модели
# ============================================================================
import pickle

# Сохраняем лучшую модель
best_model = results['xgboost']['model']
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print("💾 Лучшая модель сохранена в файл: best_model.pkl")
print("   Вы можете загрузить её позже командой:")
print("   with open('best_model.pkl', 'rb') as f:")
print("       model = pickle.load(f)")
print("\n")

print("🎉 ВСЁ ГОТОВО! Успехов в изучении ML! 🚀")