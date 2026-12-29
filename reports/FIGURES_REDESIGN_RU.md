# Атлас проверенных рисунков V0.1–V0.4

В рабочей серии 31 оригинальная композиция. Публикационные версии — векторные PDF и редактируемые SVG, обзорные PNG экспортированы при 400 dpi. Расчётная ширина 178 мм для двух колонок. Для одной колонки следует выносить отдельные панели и заново проверять размер шрифта. Это стилизация для научной работы, не гарантия редакционной приёмки.

[Указатель файлов и источников](../figures/review/manifest.csv) · [Схемы](../experiments/review/plates.py) · [Графики](../experiments/review/atlas.py) · [Численный архив](../data/review) · [Итог](INDEPENDENT_AUDIT_RU.md)

## Что изменилось

- Изучены непосредственно рисунки 1 и 2 [вертикальной ловушки](https://doi.org/10.1103/wh14-rd9k), рисунки 5 и 6 [учебной поверхностной установки](https://doi.org/10.1088/1361-6552/ac3b93) и пространственный рисунок 3 [работы о кулоновских кристаллах](https://arxiv.org/abs/2312.17586). Отдельно учтены [измерение нелинейного сопротивления](https://www.sciencedirect.com/science/article/abs/pii/S0032591023005016) и [исследование переключений](https://arxiv.org/abs/2610.01387). Применены раздельные проекции, функциональное выделение каналов и единый масштаб. Иллюстрации авторов не копировались.
- Геометрия задана векторными примитивами и проекцией координат. Микросферы в пространственном виде увеличены. Оптика предложена для регистрации, не показана как факт сборки. Цвет различает функции, маркировка портов сохраняет смысл без цвета.
- Электрические схемы функциональные. Приняты обозначения усилителя, источников, портов и сигналов. Внутренних компонентов и топологии защиты нет в источниках. Поэтому схема принципиальных соединений не выпускалась.
- Сопоставление платформ по «эффективным узлам» из старого рисунка 01 V0.4 исключено. Физические частицы, кадры, столбцы признаков и ранг разделены. Карта удержания показывает число успешных запусков. Нет сглаживания между режимами.
- Графики пилота и повтора WP1 сведены к общим сюжетам, повторные и архивные версии сохранились в исходных отчётах. Сканы дополнительных электродов и осцилляторов выделены как исторические. Их нельзя считать проверкой пятиэлектродного устройства. Атлас перерабатывает сюжеты, не является постраничной копией каждой исторической панели.

## Проверка и воспроизведение

Из корня проекта выполните `python experiments/review/atlas.py runs/plates`. Файлы получают одинаковые основы имён во всех трёх форматах. SVG хранит текст, PDF встраивает шрифты. Проверены рендеры PDF, расположение осей, легенд, подписей и портов, выполнена проверка монохромных вариантов. Для выбранных графиков после проверки перенесены легенды, расширен диапазон видимости частиц и изменена нижняя граница логарифмической шкалы. Точечные интервалы не означают одновременного покрытия. Сырые значения сохраняются без округления для рисунка.

### 01 · Установка

![Установка](../figures/review/01_trap.png)

Four rods, end cap and simulated stroboscopic section at 2500 V peak, 80 Hz, 260 V DC. Optical path conceptual.

[PDF](../figures/review/01_trap.pdf) · [SVG](../figures/review/01_trap.svg) · [PNG](../figures/review/01_trap.png)

### 02 · Команды

![Команды](../figures/review/02_control.png)

RF and bias commands. CT is the documented transformer reference. Differential bias requires separate outputs.

[PDF](../figures/review/02_control.pdf) · [SVG](../figures/review/02_control.svg) · [PNG](../figures/review/02_control.png)

### 02 · Порты

![Порты](../figures/review/02_ports.png)

Separate functional output requirements. No unverified summing circuit, common ground or isolation network is specified.

[PDF](../figures/review/02_ports.pdf) · [SVG](../figures/review/02_ports.svg) · [PNG](../figures/review/02_ports.png)

### 03 · Несущие

![Несущие](../figures/review/03_carriers.png)

Separate AM and phase-continuous FM runs for the same six symbols. Dashed lines bound the carrier.

[PDF](../figures/review/03_carriers.pdf) · [SVG](../figures/review/03_carriers.svg) · [PNG](../figures/review/03_carriers.png)

### 03 · Виртуальные узлы

![Виртуальные узлы](../figures/review/03_slots.png)

N=8. Four exposures per symbol. Centre height is centred for display only. The readout uses all 96 coordinates at symbol end.

[PDF](../figures/review/03_slots.pdf) · [SVG](../figures/review/03_slots.svg) · [PNG](../figures/review/03_slots.png)

### 04 · Архитектуры

![Архитектуры](../figures/review/04_architectures.png)

Location of physical processing, feature extraction and trained parameters.

[PDF](../figures/review/04_architectures.pdf) · [SVG](../figures/review/04_architectures.svg) · [PNG](../figures/review/04_architectures.png)

### 05 · Пилот

![Пилот](../figures/review/05_pilot.png)

Pilot Al₂O₃. Target classes in input space and archived accuracy intervals under diameter variation.

[PDF](../figures/review/05_pilot.pdf) · [SVG](../figures/review/05_pilot.svg) · [PNG](../figures/review/05_pilot.png)

### 06 · Поле

![Поле](../figures/review/06_field.png)

Boundary variants and 100 interior samples. Agreement between numerical fields does not establish the hardware transfer function.

[PDF](../figures/review/06_field.pdf) · [SVG](../figures/review/06_field.svg) · [PNG](../figures/review/06_field.png)

### 07 · Сходимость

![Сходимость](../figures/review/07_convergence.png)

One-bead radial variational equation and full trajectory differences relative to 256 steps.

[PDF](../figures/review/07_convergence.pdf) · [SVG](../figures/review/07_convergence.svg) · [PNG](../figures/review/07_convergence.png)

### 08 · Обучение PNN

![Обучение PNN](../figures/review/08_pnn.png)

Each task uses its own loss. Filled symbols pass Holm across 28 tests. Right panel shows independent runs and mean ticks.

[PDF](../figures/review/08_pnn.pdf) · [SVG](../figures/review/08_pnn.svg) · [PNG](../figures/review/08_pnn.png)

### 09 · Связи

![Связи](../figures/review/09_couplings.png)

Relative link sensitivity to three common controls at step 0.00025. Right panel uses 18 features and pointwise 95% t intervals.

[PDF](../figures/review/09_couplings.pdf) · [SVG](../figures/review/09_couplings.svg) · [PNG](../figures/review/09_couplings.png)

### 10 · Перенос

![Перенос](../figures/review/10_transfer.png)

Ablations and digit task. The pixel control uses 64 inputs, the full trajectories use 192. Points are trials, bars are means.

[PDF](../figures/review/10_transfer.pdf) · [SVG](../figures/review/10_transfer.svg) · [PNG](../figures/review/10_transfer.png)

### 11 · Импульсная пара

![Импульсная пара](../figures/review/11_pulse.png)

DOP853, 55 Hz, 1800 to 2750 V for one period, two identical spheres. Gap measured from pulse end.

[PDF](../figures/review/11_pulse.pdf) · [SVG](../figures/review/11_pulse.svg) · [PNG](../figures/review/11_pulse.png)

### 12 · Восстановление

![Восстановление](../figures/review/12_recovery.png)

One deterministic preparation, five events. Residual after best particle assignment, plotted floor 10⁻⁸ µm.

[PDF](../figures/review/12_recovery.pdf) · [SVG](../figures/review/12_recovery.svg) · [PNG](../figures/review/12_recovery.png)

### 13 · Память

![Память](../figures/review/13_memory.png)

Combined drive. Twelve streams with 95% t intervals. PCA fit on training data only.

[PDF](../figures/review/13_memory.pdf) · [SVG](../figures/review/13_memory.svg) · [PNG](../figures/review/13_memory.png)

### 14 · Маска

![Маска](../figures/review/14_slots.png)

Same eight particles, 320 samples/s, identical seeds. PCA below 96 features. Eight paired streams with 95% t intervals.

[PDF](../figures/review/14_slots.pdf) · [SVG](../figures/review/14_slots.svg) · [PNG](../figures/review/14_slots.png)

### 15 · Прогноз

![Прогноз](../figures/review/15_forecast.png)

Original split-dependent normalization versus fixed scaling. N denotes particle count. Each dot is one stream, ticks show means.

[PDF](../figures/review/15_forecast.pdf) · [SVG](../figures/review/15_forecast.svg) · [PNG](../figures/review/15_forecast.png)

### 16 · Контроли

![Контроли](../figures/review/16_controls.png)

Six features each. Offset traps use different drives. FD is the local derivative about a noisy trajectory. Dots indicate runs and ticks means.

[PDF](../figures/review/16_controls.pdf) · [SVG](../figures/review/16_controls.svg) · [PNG](../figures/review/16_controls.png)

### 17 · Забывание

![Забывание](../figures/review/17_fading.png)

Same input without thermal noise. Positions are compared with and without optimal permutation. Five preparation pairs per N.

[PDF](../figures/review/17_fading.pdf) · [SVG](../figures/review/17_fading.svg) · [PNG](../figures/review/17_fading.png)

### 18 · Карта режимов

![Карта режимов](../figures/review/18_map.png)

Eight particles. Cell centres are sampled settings, not a continuous scale. Crosses mark fewer than four completed trials. Values above seven use the darkest shade.

[PDF](../figures/review/18_map.pdf) · [SVG](../figures/review/18_map.svg) · [PNG](../figures/review/18_map.png)

### 19 · Сечения и спектр

![Сечения и спектр](../figures/review/19_dynamics.png)

Unforced, eight particles. Last 40 strobes at 55 Hz for completed windows. Spectra use 64 periods and four frames per period. Display floor 10⁻¹⁴.

[PDF](../figures/review/19_dynamics.pdf) · [SVG](../figures/review/19_dynamics.svg) · [PNG](../figures/review/19_dynamics.png)

### 20 · Показатели Ляпунова

![Показатели Ляпунова](../figures/review/20_lyapunov.png)

I–V correspond to (N,V,Hz) = (8,2500,80), (8,2450,55), (4,2600,55), (8,3350,80), (8,2150,55). Asterisk denotes a new perturbation direction.

[PDF](../figures/review/20_lyapunov.pdf) · [SVG](../figures/review/20_lyapunov.svg) · [PNG](../figures/review/20_lyapunov.png)

### 21 · Разброс

![Разброс](../figures/review/21_variation.png)

N=8, coordinate readout. Raw clipped scores with pointwise 95% t intervals. One exit at 10% charge, 11 survivors there, 12 elsewhere.

[PDF](../figures/review/21_variation.pdf) · [SVG](../figures/review/21_variation.svg) · [PNG](../figures/review/21_variation.png)

### 22 · Трение и полоса

![Трение и полоса](../figures/review/22_drag.png)

Full RF, matched viscosity in Stokes coefficient and Reynolds number. Command lag is a first-order model. Pointwise 95% t intervals.

[PDF](../figures/review/22_drag.pdf) · [SVG](../figures/review/22_drag.svg) · [PNG](../figures/review/22_drag.png)

### 23 · Заряд и регистрация

![Заряд и регистрация](../figures/review/23_sampling.png)

Crosses denote exits at the indicated charge ratios. Vertical position of crosses is for display only. Camera decimation holds the last frame. Pointwise 95% t intervals.

[PDF](../figures/review/23_sampling.pdf) · [SVG](../figures/review/23_sampling.svg) · [PNG](../figures/review/23_sampling.png)

### 24 · Размер системы

![Размер системы](../figures/review/24_size.png)

Five streams at each small N with 95% t intervals. Separate V0.2 large loads at nominal size and 2500 V, two preparations each. Coincident markers may overlap.

[PDF](../figures/review/24_size.pdf) · [SVG](../figures/review/24_size.svg) · [PNG](../figures/review/24_size.png)

### 25 · Конфигурации пилота

![Конфигурации пилота](../figures/review/25_shapes.png)

V0.1 ideal field. Shared coordinate limits and height scale clipped at ±0.45 mm.

[PDF](../figures/review/25_shapes.pdf) · [SVG](../figures/review/25_shapes.svg) · [PNG](../figures/review/25_shapes.png)

### 26 · Перестройка и ранг

![Перестройка и ранг](../figures/review/26_rank.png)

Ideal pilot potential. Archived rank belongs to a different control space from the five-conductor model.

[PDF](../figures/review/26_rank.pdf) · [SVG](../figures/review/26_rank.svg) · [PNG](../figures/review/26_rank.png)

### 27 · Ранние контроли

![Ранние контроли](../figures/review/27_previous.png)

Historical protocols. Nine-channel trials at 0.5 µm measurement noise. Errors and regression loss must be compared within task only.

[PDF](../figures/review/27_previous.pdf) · [SVG](../figures/review/27_previous.svg) · [PNG](../figures/review/27_previous.png)

### 28 · Передача импульса

![Передача импульса](../figures/review/28_cascade.png)

Earlier multichannel model. The receiving cell did not meet the cascade criterion in 30 settings.

[PDF](../figures/review/28_cascade.pdf) · [SVG](../figures/review/28_cascade.svg) · [PNG](../figures/review/28_cascade.png)

### 29 · Обзор режимов

![Обзор режимов](../figures/review/29_screen.png)

Different sampling designs. Counts are not probabilities of physical states. Periodicity alone does not demonstrate computing.

[PDF](../figures/review/29_screen.pdf) · [SVG](../figures/review/29_screen.svg) · [PNG](../figures/review/29_screen.png)
