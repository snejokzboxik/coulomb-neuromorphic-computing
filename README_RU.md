# Нейроморфные вычисления на кулоновских кристаллах

[English](README.md) · [План](ROADMAP.md) · [Задачи и зависимости](RESEARCH_TASKS.md) · [Отчёт](reports/RESULTS_RU.md)

Исследуем, как диссипация, кулоновское взаимодействие и электрическое управление определяют вычислительные свойства заряженных микросфер в атмосферном воздухе. Основные направления — **физические резервуары** с обучаемым считыванием и **физические нейронные сети** с обучаемыми параметрами поля. Импульсные и осцилляторные режимы остаются дополнительными. Геометрия ловушки и окончательный набор бенчмарков ожидают согласования.

Все результаты численные. В пилотной модели пара с фиксированным порогом решила XOR и задачу окружностей на 1000 из 1000 примеров каждую. Такой же результат дала простая цифровая модель. Разброс диаметров 1% снизил точность на окружностях до 72,25% в 400 испытаниях. Экспериментального подтверждения и доказанного преимущества нет.

## Воспроизведение в PowerShell с Python 3.12

~~~powershell
git clone https://github.com/snejokzboxik/coulomb-neuromorphic-computing.git
Set-Location coulomb-neuromorphic-computing
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python run.py reproduction01
.venv/Scripts/python benchmarks/temporal.py
~~~

Полный расчёт из корня записывает в runs/reproduction01 массивы, журналы, версии, конфигурацию, графики и comparison.json. Для нового запуска задайте другое имя. Текст HTML остаётся историческим. Числа сверяйте с отчётом сравнения. [Временной пример](docs/TEMPORAL.md) выполняется отдельно в runs/temporal-example, повторная запись защищена.

## Навигация

- [Исходные модели](src), [эксперименты](experiments), [бенчмарки](benchmarks), [конфигурации](configs) и [тесты](tests).
- [Данные](data/README.md), [рисунки](figures), [ноутбук](notebooks) и [проверка повторного запуска](reports/REPRODUCTION.md).
- [Физическая модель](docs/PHYSICAL_MODEL.md), [архитектуры](docs/NEUROMORPHIC_ARCHITECTURES.md), [численные проверки](docs/NUMERICAL_VALIDATION.md), [экспериментальные ограничения](reports/FEASIBILITY_REPORT.md).
- [Литература](literature/LITERATURE_REVIEW.md), [библиография](literature/references.bib), [границы новизны](literature/NOVELTY_ANALYSIS.md).

Следуйте [правилам совместной работы](CONTRIBUTING.md). Используйте [CITATION.cff](CITATION.cff) и точную ревизию проекта. Лицензия не назначена.
