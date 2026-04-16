# Trenowanie Unitree G1 za pomocą frameworku skrl

Framework do uczenia ze wzmocnieniem (RL) robota Unitree G1 w zadaniu utrzymania równowagi w pozycji stojącej, wykorzystujący bibliotekę skrl i środowisko MuJoCo.

## Spis treści

- [Wymagania](#wymagania)
- [Instalacja](#instalacja)
- [Użycie](#użycie)
- [Struktura projektu](#struktura-projektu)
- [Środowisko UnitreeG1StandingEnv](#środowisko-unitreeg1standingenv)
- [Konfiguracja PPO](#konfiguracja-ppo)
- [Nagrody](#nagrody)

---

## Wymagania

- Python 3.10+
- MuJoCo (włączone w Gymnasium)
- Plik modelu `./models/scene.xml` (MuJoCo XML dla Unitree G1)

---

## Instalacja

### Windows

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Linux/macOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Instalacja zależności

```bash
uv sync
```

### Tryby środowiska (GPU domyślnie / CPU osobno)

Domyślnie (`main`) projekt jest skonfigurowany pod trening GPU (CUDA + MuJoCo EGL na Linux).

CPU-only:

```bash
uv sync --extra cpu
```

---

## Użycie

```bash
uv run python ./trainer.py
```

Przykład treningu GPU (domyślnie):

```bash
uv run python ./trainer.py --device cuda --mujoco-gl auto
```

Przykład treningu CPU:

```bash
uv run python ./trainer.py --device cpu --mujoco-gl osmesa
```

Domyślnie trening działa headless (bez renderu) dla lepszej wydajności; podgląd można wymusić przez `--render`.

---

## Struktura projektu

### `unitree_g1_env.py`

Definicja środowiska Gymnasium `UnitreeG1StandingEnv` dziedziczącego po `MujocoEnv`.

**Kluczowe cechy:**

- **Akcje (15D):** Tylko dolne ciało (12 stawów nóg + 3 pas biodrowy). Ręce pozostają pasywne (zero torque).
- **Obserwacje (nq+nv):** Pozycje i prędkości wszystkich stawów.
- **Przestrzeń akcji:** `Box(-1.0, 1.0, shape=(15,))`

### `g1_skrl.py`

Główny skrypt treningowy z agentem PPO.

**Architektura modeli:**

- **Policy:** 3-warstwowa sieć MLP (256→256→15) + Gaussian head
- **Value:** 3-warstwowa sieć MLP (256→256→1)

---

## Konfiguracja PPO

```text
rollouts:        2048
learning_epochs: 10
mini_batches:    32
discount_factor: 0.99
lambda_gae:      0.95
timesteps:       1,000,000
```

---

## Środowisko UnitreeG1StandingEnv

### Komponenty nagrody

| Komponent          | Waga   | Opis                                        |
|--------------------|--------|---------------------------------------------|
| `healthy_reward`   |  1.0   | Utrzymanie `z` w zakresie [0.5, 2.0] m      |
| `upright_bonus`    |  2.0   | Bonus za upright orientation (IMU quaternion w²) |
| `control_cost`     | -0.05  | Kara za duże torques                        |
| `velocity_penalty` | -0.1   | Kara za ruch środka masy (xy velocity)      |

### Całkowita nagroda

```text
reward = healthy + 2.0*upright - 0.05*ctrl² - 0.1*vel_xy²
```

### Logika sterowania

```python
# Tylko dolne ciało (15 actuators)
full_ctrl[0:15] = denormalize(action, actuator_ranges[0:15])
full_ctrl[15:27] = 0.0  # Ręce pasywne
```

### Warunki zakończenia

- `terminated`: `z < 0.5m` lub `z > 2.0m` (configurable)
