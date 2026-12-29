# WP1 clean-environment reproduction

The starting point was [the pilot tag](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.1-pilot-study). After reorganization, the complete pilot pipeline ran locally on Windows with CPython 3.12.10 and a new virtual environment installed from requirements.txt. The working directory was runs/wp1-clean. This checks computational repeatability using the original algorithms. An independent research group's audit remains open.

~~~sh
python run.py wp1-clean
python tests/verify_archive.py runs/wp1-clean
~~~

The [comparison](../data/wp1-clean/comparison.json) found zero changes in all 45 accuracy rows, identical test RF projections for all five tasks and zero maximum difference in eight Floquet spectral radii. Ten plots were regenerated in each of PNG, SVG and PDF. The [file-level check](../data/wp1-clean/archive_check.json) compared array values, including equal NaNs, and normalized text lines. All 195 raw files and 26 of 27 processed files matched. In [switch.txt](../data/wp1-clean/switch.txt) the maximum difference from the [pilot](../data/pilot/processed/switch.txt) was 5.31 × 10⁻¹⁵ or less. The final signs and first positive sample indices agreed in every row. Original reference arrays remain unchanged.

The split audit reconstructs training, validation and test inputs from distinct seeds and checks for identical feature rows. The four logical inputs recur with independent noise. The pilot's random-setting and sensitivity controls reuse test examples and do not constitute independent confirmatory trials. Physical limits of actual electrodes, calibration uncertainty and a complete leakage review remain open in WP1. The pilot uses the legacy scikit-learn C parameter and emits a deprecation warning with the pinned release.

The primary source hashes at launch, configuration, Python version and installed distribution versions are under [data/wp1-clean](../data/wp1-clean). Repeated identical raw arrays are omitted. The separate temporal example and later tests are outside the pilot hash manifest.

## Regenerated WP1 figures

The [pilot report](RESULTS_RU.md) contains the full shared text and three tables. The local HTML copy for this replay used that text with regenerated figures. The panels below preserve that rendering. Compare their underlying data using the checks above. The source is [figures.py](../experiments/figures.py).

### Схема элемента и предлагаемой установки

![Схема элемента и предлагаемой установки](../reports/../figures/01_device.svg)

### Матрица полных жёсткостей для входа (1,−1), до и после обучения XOR

![Матрица полных жёсткостей для входа (1,−1), до и после обучения XOR](../figures/wp1-clean/04_K.svg)

### Слева равновесная передаточная функция XOR, справа ход оптимизации

![Слева равновесная передаточная функция XOR, справа ход оптимизации](../figures/wp1-clean/06_learning.svg)

### Контрольные модели для двух успешных задач

![Контрольные модели для двух успешных задач](../figures/wp1-clean/07_controls.svg)

### Чувствительность к диаметру, заряду и RF

![Чувствительность к диаметру, заряду и RF](../figures/wp1-clean/08_noise.svg)

### Шесть частиц в четырёх потенциалах. Цвет обозначает y в пределах ±0,45 мм

![Шесть частиц в четырёх потенциалах. Цвет обозначает y в пределах ±0,45 мм](../figures/wp1-clean/02_shapes.svg)

### Слева устойчивые синие и неустойчивые красные точки одиночной сферы при разных DC, справа переход цепочки

![Слева устойчивые синие и неустойчивые красные точки одиночной сферы при разных DC, справа переход цепочки](../figures/wp1-clean/03_regimes.svg)

### Сингулярный спектр парных блоков и насыщение ранга

![Сингулярный спектр парных блоков и насыщение ранга](../figures/wp1-clean/05_rank.svg)

### Перенос настроек и размер кластера

![Перенос настроек и размер кластера](../figures/wp1-clean/09_size.svg)

### Остаточный изгиб тройки после импульсов и вынужденные движения пары

![Остаточный изгиб тройки после импульсов и вынужденные движения пары](../figures/wp1-clean/10_modes.svg)

## Основание для проверки пилота

Гипотеза пилота состоит в том, что изменение поля позволяет переключать функцию пары при одном пороге. В модели RF с диссипацией при 180 Гц номинальные XOR и окружности дали по 1000/1000. Квадратичный цифровой контроль также решает обе задачи. При разбросе диаметра 1% точность на окружностях упала до 72,25% в 400 испытаниях. Устойчивость функции при замене частиц не подтверждена. Эти числа относятся к исходной модели пилота.

[Полный протокол и контрольные опыты](RESULTS_RU.md) · [Уравнения](../docs/PHYSICAL_MODEL.md) · [Параметры](../configs/config.json) · [Исходные массивы](../data/pilot/raw) · [Таблицы](../data/pilot/processed) · [Модель](../src/model.py) · [Запуск](../run.py)

Для пилота с Al₂O₃ диаметром 30 мкм решение о срабатывании задаёт один порог $\overline{\Delta z}<537{,}45\,\mu\mathrm{m}$. Вертикальная ось пилота $y$ отличается от вертикальной оси $z$ в V0.2.
