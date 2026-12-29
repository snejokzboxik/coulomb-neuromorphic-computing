# Нейроморфные вычисления на кулоновских кристаллах

[Итог аудита](reports/INDEPENDENT_AUDIT_RU.md) · [Физика](reports/PHYSICAL_MODEL_AUDIT_RU.md) · [Метрики](reports/BENCHMARK_AUDIT_RU.md) · [Эксперимент](reports/EXPERIMENTAL_FEASIBILITY_RU.md) · [Атлас](reports/FIGURES_REDESIGN_RU.md)

![Trap](figures/review/01_trap.png)

[English](README.md) · [Индекс отчётов](reports/README.md) · [Итог V0.3](reports/V03_FINAL_RU.md)

Какие вычисления может выполнять ансамбль заряженных микросфер в воздухе при атмосферном давлении? Мы исследуем, как взаимодействие частиц, сопротивление воздуха и электрическое управление влияют на память, обучение и пороговый отклик.

**Проверка V0.4.** Проверяем физическую реализуемость в модели. Для текущих оценок используйте пересчитанные таблицы. Исходную серию PR #34 сохранили для сравнения.

## Ловушка и частицы

В вертикальной ловушке четыре стержня диаметром 0,7 мм расположены на расстоянии 3,45 мм от оси, свободный радиус 3,1 мм. Диаметр нижнего торца 2,8 мм, гравитация направлена вниз. Длина стержней 16 мм принята для модели. Диапазон 500–4000 В при 40–150 Гц трактуем как пиковое напряжение стержня относительно земли. Для соседних противофазных каналов пик разности вдвое больше. Торец 100–300 В. Нужна калибровка. Номинальная сфера SiO₂ диаметром 40 мкм при плотности 2200 кг/м³ имеет массу 73,72 нг и заряд в модели 80 000 e. [Источник геометрии и допущения](docs/V02_FIELD.md).

## Результаты и ограничения

- [PRC](reports/PRC.md). Восемь сфер, комбинированный вход и 24 координаты дают MC 3,615, нелинейную часть IPC 0,375, NARMA10 0,745 и MG-1 0,114. Локальная производная характеризует нелинейность всей системы. Вклад отдельного механизма пока не выделен.
- [PNN](reports/PNN.md). Обучаются параметры воздействия. Для 1, 2, 4 и 8 частиц на семи задачах совместная оптимизация превзошла настройку усилений в 7 из 28 сравнений, уступила в 3. В остальных 18 различия статистически не установлены после поправки Холма.
- [SNN](reports/SNN.md). Пара различает интервалы между импульсами. Все три контроля прошли 20 из 20 одинаковых пар и 1 из 20 при разбросе зарядов 1%. Способность к повторному срабатыванию и передаче импульса требует проверки.

![Физические и цифровые компоненты](figures/review/04_architectures.png)

## Отчёты

- V0.4 (PR #34) · [Итог](reports/V04_FINAL_RU.md) · [Литература](reports/V04_LITERATURE_RU.md) · [Аудит](reports/V04_AUDIT_RU.md) · [Память и IPC](reports/V04_MEMORY_RU.md) · [Бенчмарки](reports/V04_BENCHMARKS_RU.md) · [Динамика](reports/V04_DYNAMICS_RU.md) · [Робастность](reports/V04_ROBUSTNESS_RU.md) · [Протокол](reports/V04_EXPERIMENTAL_RU.md) · [Схемы установки](reports/V04_EXP_DIAGRAMS_RU.md)
- V0.3 (PNN) · [Итог](reports/V03_FINAL_RU.md) · [Аудит](reports/V03_AUDIT_RU.md) · [Динамика](reports/V03_DYNAMICS_RU.md) · [Обучение](reports/V03_PNN_RU.md) · [Робастность](reports/V03_ROBUSTNESS_RU.md) · [Лабораторная проверка](reports/V03_EXPERIMENTAL_RU.md)
- V0.2 · [Исторический отчёт](reports/V02_RU.md) · [Исправленные сравнения](reports/AUDIT_V02_RU.md) · [Три метода](reports/THREE_RU.md)
- V0.1 · [Пилот](reports/RESULTS_RU.md) · [Повтор WP1](reports/REPRODUCTION.md) · [Осуществимость](reports/FEASIBILITY_REPORT.md) · [Редакционная заметка](reports/LETTER_OUTLINE.md)

## Воспроизведение

Клонируйте репозиторий, создайте окружение Python 3.12 и активируйте его. Команды ниже выполняются из корня проекта.

~~~sh
git clone https://github.com/snejokzboxik/coulomb-neuromorphic-computing.git
cd coulomb-neuromorphic-computing
python -m venv .venv
# Linux / macOS
. .venv/bin/activate
# Windows PowerShell instead
# .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke.py
~~~

Проверка строит рисунки во временной копии. Полные запуски ниже ресурсоёмки. Выберите новое имя для каждой серии в runs/. Для старых чисел используйте [соответствующую ревизию](docs/CONSOLIDATION.md). Отдельные команды трёх методов приведены в [протоколе](reports/THREE_RU.md).

~~~sh
python run.py pilot_copy
python run_v02.py baseline_copy all
python run_pnn03.py pnn_copy all
python run_prc04.py prc_copy all
~~~

[src](src) · [experiments](experiments) · [benchmarks](benchmarks) · [notebooks](notebooks) · [configs](configs) · [data](data/README.md) · [figures](figures) · [tests](tests) · [docs](docs) · [literature](literature) · [reports](reports/README.md)

Следующие шаги — независимая проверка памяти, перенос обучения между парами, повторный сброс и калибровка поля. Эксперимент ожидает согласования геометрии. Лицензия не выбрана.

[Roadmap](ROADMAP.md) · [Tasks](RESEARCH_TASKS.md) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff)
