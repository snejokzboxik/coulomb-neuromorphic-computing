# V0.4 — Комплект научных иллюстраций экспериментальной реализации PRC

> **Первоначальная серия PR #34.** Числа до коррекции сохранены для истории. Для выводов о прогнозе, нелинейности, масках и динамических режимах используйте [независимую проверку](INDEPENDENT_AUDIT_RU.md), [пересчёт](BENCHMARK_AUDIT_RU.md) и [новые рисунки](FIGURES_REDESIGN_RU.md).

> **Важно:** все электрические схемы, оптические оси и блоки усилителей ниже представляют собой **предлагаемый концептуальный проект (proposed conceptual design)**. Установка в таком виде **не собрана**, схемы **не являются рабочей конструкторской документацией**. Реальная высоковольтная изоляция, разрядные резисторы, токоограничение, защитные блокировки, выбор моделей усилителей/ЦАП/камер и допуск к работе с напряжением до 4 кВ требуют квалифицированной лабораторной проверки. Предыдущие численные результаты V0.1–V0.4 **не изменялись**.

Каталог материалов: [figures/v04_exp](../figures/v04_exp) · Манифест фигур: [figure_manifest.csv](../data/v04_exp/figure_manifest.csv) · Координаты равновесия ($N = 8$): [trap_eq8_coords.csv](../data/v04_exp/trap_eq8_coords.csv) · Выборки сигналов V0.4: [waveforms_v04_sample.csv](../data/v04_exp/waveforms_v04_sample.csv), [timecode_slots.csv](../data/v04_exp/timecode_slots.csv) · Генератор: [make_exp_figures.py](../experiments/v04_exp/make_exp_figures.py).

## Соглашение по электродам, напряжениям и фазам

Геометрия основана на [docs/V02_FIELD.md](../docs/V02_FIELD.md) (по [Rybin et al., *Phys. Rev. A* 112, 033501 (2025)](https://doi.org/10.1103/wh14-rd9k)):

|Электрод|Положение (мм)|Размер|Потенциал / фаза|Примечание|
|---|---|---|---|---|
|`E1`|`(+3,45; 0)`|Ø 0,7 мм, $z \in [-3; +13]$*|RF $0^\circ$ ($+A\cos\phi$)|Независимый канал в `Dipole + DC`|
|`E2`|`(0; +3,45)`|Ø 0,7 мм, $z \in [-3; +13]$*|RF $180^\circ$ ($-A\cos\phi$)|Объединён с `E4`|
|`E3`|`(−3,45; 0)`|Ø 0,7 мм, $z \in [-3; +13]$*|RF $0^\circ$ ($+A\cos\phi$)|**Не закорачивать** с `E1` в `Dipole + DC`|
|`E4`|`(0; −3,45)`|Ø 0,7 мм, $z \in [-3; +13]$*|RF $180^\circ$ ($-A\cos\phi$)|Объединён с `E2`|
|`E5`|`(0; 0)`|Ø 2,8 мм, $z \in [-3; 0]$*|DC `100–300 В` (ном. `260 В`)|Удержание против гравитации ($-\mathbf{g}\parallel -z$)|

*\* Длина стержней 16 мм и форма торцов — принятые допущения модели. Амплитуда $A \in [500; 4000]\text{ В}$ (номинал $2500\text{ В}$) трактуется как **пиковое напряжение одного стержня относительно земли** (пиковая разность между соседними противофазными стержнями $2A$, размах peak-to-peak $4A$). Номинальные частицы: 8 сфер SiO₂ Ø 40 мкм ($\rho = 2200\text{ кг/м}^3$, $m = 73{,}72\text{ нг}$, $Q = 80\,000\,e$ — принятая оценка).*

---

## Рисунок 1. Общая экспериментальная установка

![Общая экспериментальная установка: вид сбоку, поперечное сечение и функциональная схема](../figures/v04_exp/fig01_apparatus.png)

**Файлы:** [PDF](../figures/v04_exp/fig01_apparatus.pdf) · [SVG](../figures/v04_exp/fig01_apparatus.svg) · [TikZ `.tex`](../figures/v04_exp/sources/fig01_apparatus.tex)

**Пояснение (RU).** Панель **(a)** показывает ортографический вид сбоку ($x$–$z$, в масштабе): стержни `E1`, `E3`, проекция задних стержней `E2/E4` (пунктир), нижний торец `E5`, направление гравитации $\mathbf{g}$, предлагаемую ветрозащитную камеру (1 атм), оптическую ось подсветки/камеры (штрихпунктир) и вынесенную врезку с реальными промоделированными координатами 8 сфер при $z_0 \approx 1{,}74\text{ мм}$. Панель **(b)** показывает поперечное сечение $x$–$y$ в масштабе с указанием зазора $r_0 = 3{,}1\text{ мм}$, фаз `0°/180°` и предлагаемых диагональных осей наблюдения (`Cam A`, опционально `Cam B` для 3D-реконструкции). Панель **(c)** разделяет низковольтный тракт (`PC → AWG/DAC`), предлагаемый высоковольтный блок с блокировкой, оптический путь и синхронный строб-триггер камеры (`80 / 320 fps`).

*Caption (EN).* **Proposed five-electrode vertical quadrupole trap apparatus for physical reservoir computing (conceptual design, not built).** (a) Orthographic $x$–$z$ side view drawn to scale showing rods `E1, E3` (Ø0.7 mm, clearance $r_0 = 3.1$ mm, assumed span 16 mm), rear rods `E2, E4`, lower DC end-cap `E5` (Ø2.8 mm), gravity $\mathbf{g}$, proposed optical path, and actual simulated equilibrium coordinates of 8 SiO₂ microspheres (40 µm) at $z_0 \approx 1.74$ mm (left inset). (b) Scale $x$–$y$ cross-section indicating antiphase RF rod pairs ($0^\circ/180^\circ$) and proposed diagonal imaging axes. (c) Conceptual instrumentation flow separating low-voltage control, proposed HV amplifiers (single-rod peak $A = 500$–$4000$ V vs. GND), synchronized strobe trigger, and offline Ridge readout.

---

## Рисунок 2. Электрические схемы шести способов управления

![Электрические схемы шести способов управления V0.4](../figures/v04_exp/fig02_six_control_circuits.png)

**Файлы:** [PDF](../figures/v04_exp/fig02_six_control_circuits.pdf) · [SVG](../figures/v04_exp/fig02_six_control_circuits.svg) · [Circuitikz `.tex`](../figures/v04_exp/sources/fig02_circuits.tex)

**Пояснение (RU).** Приведены стандартные функциональные электротехнические схемы (источники, сумматоры $\Sigma$, умножители $\times$, DDS/VCO $\int 2\pi f\,dt$, усилители, земля, точки соединения `●` и дуги обхода при пересечении без контакта) для всех шести режимов V0.4. Особое внимание уделено панели **(e) Dipole + DC**: электроды `E1` и `E3` питаются от **двух независимых усилителей** `HV1` и `HV3` с противоположными добавками $\pm \Delta U_d u_k(t)$ — их нельзя соединять общей шиной. В панели **(d) FM** подчёркнуто, что фиксированный опорный тактовый сигнал камеры (80 Гц) постепенно расходится по фазе с частотно-модулированной несущей. В панели **(f) Time Coding** вход $u_k$ умножается на фиксированную маску $m_j$ на частоте 320 Гц, и тот же тактовый сигнал стробирует камеру.

*Caption (EN).* **Proposed conceptual electrical schematics of the six V0.4 control modes (not construction-ready).** (a) AM, (b) DC end-cap bias, (c) AM + DC combined, (d) continuous-phase FM via DDS/VCO phase accumulation, (e) Dipole + DC with **independent** HV summing amplifiers `HV1` (`E1`) and `HV3` (`E3`) preventing shorting of opposing dipole terms, and (f) Time Coding (`u_k m_j` at 320 Hz feeding AM + DC with synchronized 320 Hz camera trigger). Thick lines denote high-voltage outputs; dots denote junctions; semicircular bridges indicate non-connecting crossings.

---

## Рисунок 3. Временные диаграммы V0.4 и детализация Time Coding

![Временные диаграммы шести способов управления и подробный разбор Time Coding](../figures/v04_exp/fig03_waveforms.png)

**Файлы:** [PDF](../figures/v04_exp/fig03_waveforms.pdf) · [SVG](../figures/v04_exp/fig03_waveforms.svg) · [pgfplots `.tex`](../figures/v04_exp/sources/fig03_waveforms.tex)

**Пояснение (RU).** Все графики рассчитаны напрямую по формулам [prc04_core.py](../experiments/v04/prc04_core.py) для 6 символов $u = [0{,}85;\,-0{,}60;\,0{,}35;\,-0{,}90;\,0{,}50;\,-0{,}25]$ ($f_0 = 80\text{ Гц}$, $T = 12{,}5\text{ мс}$, `gain = 1,0`). Показаны: **(a)** несущая и огибающая AM, **(b)** DC торца с идеальным фронтом и реалистичным ФНЧ $\tau_{\mathrm{LPF}} = 2\text{ мс}$ (проверенным в [param_bandwidth.csv](../data/v04/param_bandwidth.csv)), **(c)** совместная модуляция `AM + DC`, **(d)** мгновенная частота FM и непрерывный набег фазы $\Delta\phi$ относительно фиксированного строба 80 Гц, **(e)** разность $U_1 - U_3 = 2\Delta U_d u(t)$ для `Dipole + DC`. В **(f)** развёрнуты первые 3 символа (37,5 мс, 12 слотов по 3,125 мс) режима **Time Coding**: вход $u_k$, фиксированная маска $m_j$ (`default_mask(4)`), модулированная огибающая RF и сглаженный DC ($\tau = 0{,}5\text{ мс}$), а также **реально промоделированный отклик $\Delta z_{\mathrm{com}}$ тех же 8 частиц** и 12 моментов стробирования камеры (320 fps). Виртуальные узлы — это *временны́е отсчёты одной и той же физической системы*, а не дополнительные частицы.

*Caption (EN).* **Quantitative V0.4 control waveforms and Time Coding virtual-node zoom.** Generated directly from `prc04_core.py` for six input symbols ($T = 12.5$ ms, $f_0 = 80$ Hz, gain $= 1.0$). (a) AM carrier and envelope, (b) DC end-cap bias (ideal and causal $\tau_{\mathrm{LPF}} = 2$ ms), (c) combined AM + DC, (d) FM frequency and continuous phase slip $\Delta\phi$ relative to a fixed 80 Hz strobe, (e) differential dipole drive $U_1 - U_3 = 2\Delta U_{\mathrm{dip}} u(t)$ and $U_5(t)$, and (f) detailed 3-symbol zoom of Time Coding showing held input $u_k$, mask $m_j$, modulated RF/DC envelopes ($\tau = 0.5$ ms), simulated center-of-mass response $\Delta z_{\mathrm{com}}$ of the same 8 microspheres, and 320 fps trigger instants (teal triangles).

---

## Рисунок 4. Универсальная программируемая архитектура установки

![Универсальная 4-канальная программируемая архитектура и матрица переключения режимов](../figures/v04_exp/fig04_universal_architecture.png)

**Файлы:** [PDF](../figures/v04_exp/fig04_universal_architecture.pdf) · [SVG](../figures/v04_exp/fig04_universal_architecture.svg) · [Circuitikz `.tex`](../figures/v04_exp/sources/fig04_universal_arch.tex)

**Пояснение (RU).** Одна и та же ловушка и неизменная проводка позволяют программно переключаться между всеми шестью методами управления за счёт **4 независимых каналов**: `HV-A1 → E1`, `HV-A3 → E3`, `HV-A24 → (E2, E4)` и `HV-A5 → E5`. В пяти режимах (`AM`, `DC`, `AM+DC`, `FM`, `Time Coding`) контроллер программно задаёт `DAC2 = DAC1`; в режиме `Dipole + DC` каналы `DAC1` и `DAC2` получают противофазные добавки $\pm\Delta U_d u$. Добавлены предлагаемые высоковольтные делители `1000:1` для калиброванной осциллографии истинных напряжений и фаз, контур защитной блокировки/разряда и переключаемый тактовый триггер камеры (`80` / `320 fps`).

*Caption (EN).* **Proposed universal 4-channel programmable architecture enabling software switching across all six V0.4 modes without trap modification (conceptual design).** (a) Separation into low-voltage digital control (`PC/FPGA`, `DAC1–DAC4`), proposed HV stage (`HV-A1`, `HV-A3`, `HV-A24`, `HV-A5`, 1000:1 monitor dividers, safety interlock/discharge), unchanged 5-electrode trap (`E1` and `E3` wired independently), and optical readout/offline Ridge recalibration. (b) Software mode-switching matrix specifying the exact waveform assigned to each DAC channel and camera trigger rate.

---

## Воспроизведение и проверка

~~~sh
python experiments/v04_exp/make_exp_figures.py              # быстрая пересборка из data/v04_exp/*.csv
python experiments/v04_exp/make_exp_figures.py --recompute  # полный пересчёт равновесия и траектории N=8
~~~

Исходники `.tex` используют стандартные пакеты `standalone`, `tikz`, `circuitikz` и `pgfplots`. Они предназначены для прямого редактирования и компиляции в локальном TeX Live / MiKTeX или Overleaf; в текущей среде LaTeX-компилятор не установлен, поэтому растровые и векторные экспорты (`PDF`, `SVG`, `PNG`) выполнены скриптом [make_exp_figures.py](../experiments/v04_exp/make_exp_figures.py) и проверены визуально.

**Связанные отчёты:** [Итоговый отчёт V0.4](V04_FINAL_RU.md) · [Экспериментальный протокол V0.4](V04_EXPERIMENTAL_RU.md) · [Геометрия и поле](../docs/V02_FIELD.md).
