# Fusion Hexapod – Low-Level Locomotion con CPG de 6 fases

Este proyecto implementa un pipeline de locomoción low-level para un hexápodo en Isaac Lab usando:

- **CPG de 6 fases** (una fase por pata)
- **Mapper estructurado** para convertir fase + amplitudes en targets articulares
- **PPO low-level con RSL-RL**
- **curriculum progresivo** de comandos locomotores
- **replay reproducible** leyendo automáticamente un `config.yaml`
- soporte para futura **navegación jerárquica** mediante comandos ricos

La idea es entrenar primero un **controlador low-level** que aprenda a ejecutar correctamente comandos locomotores, para luego conectar un **high-level policy** que decida hacia dónde ir, cómo girar, qué altura de paso usar, qué longitud de paso conviene y qué gait es más apropiado.

---

## Estado actual del framework low-level

La versión actual ya no usa `skrl` como backend principal de PPO.  
Ahora el entrenamiento y replay del low-level están montados sobre:

- **Isaac Lab**
- **RSL-RL (`rsl-rl-lib`)**
- **entorno `DirectRLEnv`**
- **checkpoints separados por reward y tracking**
- **persistencia automática de configuración en YAML**

Además, el entorno low-level ahora incluye:

- **curriculum mixto** (`easy / medium / hard`)
- **muestreo de comandos ricos con buckets**
- **métricas explícitas de tracking**
- **debug row por entorno**
- **replay desacoplado del código duro**, reconstruido desde `config.yaml`

---

## Estructura recomendada

```text
fusion_hexapod/
├── __init__.py
├── assets/
│   └── hexapod_cfg.py
├── controller/
│   ├── __init__.py
│   ├── cpg6.py
│   ├── gait_adapter_6phase.py
│   └── mapper.py
├── envs/
│   ├── __init__.py
│   ├── hexapod_lowlevel_6phase_env.py
│   └── hexapod_lowlevel_6phase_env_cfg.py
├── train/
│   ├── __init__.py
│   ├── train_lowlevel_6phase_ppo.py
│   └── replay_lowlevel_6phase_ppo.py
└── utils/
    ├── __init__.py
    └── paths.py
```

> Nota: en algunos entornos del repositorio el paquete puede estar bajo `hiercherical_controller/...`.  
> Ajusta los comandos según tu layout real dentro de `source/fusion_hexapod/`.

---

## Qué aprende el low-level

El **low-level PPO** todavía no resuelve navegación global.  
Su tarea es aprender a **ejecutar bien** comandos locomotores ricos sobre el CPG y el mapper, manteniendo estabilidad, altura, suavidad y seguimiento de velocidad.

---

## Comandos ricos actuales

La versión actual del entorno usa comandos ricos de **7 dimensiones**:

```python
[vx_cmd, wz_cmd, step_h, step_l, clearance, gait_id, gait_mix]
```

Donde:

- `vx_cmd`: velocidad lineal deseada hacia delante
- `wz_cmd`: velocidad angular deseada
- `step_h`: altura base del paso
- `step_l`: longitud base del paso
- `clearance`: clearance extra útil para paso/obstáculos
- `gait_id`: gait discreto
  - `0 = tripod`
  - `1 = ripple`
  - `2 = wave`
- `gait_mix`: sesgo continuo para transición/adaptación del gait

### Nota
Quisiera volver a probar solo con un gait, ya que fui muy ambicioso modificando mucho a la vez, pasar denuevo a hopf anterior especidifcado para tripod y un pseudo ripple 

### Observación importante

Antes el proyecto estaba descrito como si el comando rico fuera de 6 componentes.  
Ahora el framework actual usa **7 componentes**, porque `gait_id` y `gait_mix` existen separadamente.

---

## Qué hace el PPO low-level

La política low-level produce una acción continua de dimensión:

```python
action_space = 10
```

Estas acciones no controlan directamente una articulación por salida “raw”.  
Más bien modulan el locomotor a través del `GaitAdapter6Phase`, afectando parámetros como:

- frecuencia
- amplitudes de trayectoria
- sesgos de fase
- parámetros de acoplamiento
- ajustes residuales del patrón locomotor

La semántica exacta de cada componente depende de la implementación del adapter, pero el objetivo general es que el PPO aprenda a **deformar/controlar el locomotor base** para seguir mejor el comando.

---

## Descripción de módulos

### `assets/hexapod_cfg.py`
Configura el robot en Isaac Lab:

- path al USD
- propiedades físicas
- actuadores
- estado inicial
- sensores necesarios para locomoción

---

### `controller/mapper.py`
Convierte:

```python
(x, y, A1, A2, A3)
```

a:

```python
(hip, knee, ankle)
```

Mantiene una secuencia estructurada dentro del ciclo locomotor:

1. lift
2. forward swing
3. touchdown
4. stance push

---

### `controller/cpg6.py`
Implementa el **CPG de 6 fases**:

- una fase por pata
- acoplamiento entre patas
- frecuencia base
- transición entre gaits
- soporte para sesgos de fase y mezcla de patrones

---

### `controller/gait_adapter_6phase.py`
Traduce:

- comandos ricos
- acciones residuales del PPO

hacia:

- `freq_hz`
- amplitudes `A1`, `A2`, `A3`
- `gait_id`
- `gait_mix`
- `dphi`
- `dk`

Es la capa que conecta el comando locomotor abstracto con el CPG real.

---

### `envs/hexapod_lowlevel_6phase_env.py`
Entorno RL low-level que:

- muestrea comandos locomotores
- aplica **curriculum**
- hace step del CPG
- llama al mapper
- construye targets articulares
- aplica acciones al robot
- calcula reward
- calcula terminaciones
- expone métricas de debug y tracking

---

### `envs/hexapod_lowlevel_6phase_env_cfg.py`
Configura:

- física del entorno
- límites de estabilidad
- parámetros del curriculum
- bandas de altura
- pesos de reward
- comandos máximos por bucket
- tiempos de resample
- thresholds de terminación

---

### `train/train_lowlevel_6phase_ppo.py`
Script de entrenamiento con PPO usando **RSL-RL**.

Ahora este script:

- genera el directorio del run
- guarda `config.yaml`
- guarda `config.yaml` también dentro de `checkpoints/`
- guarda checkpoints por:
  - `best_reward.pt`
  - `best_tracking.pt`
  - `last.pt`
  - `final.pt`

---

### `train/replay_lowlevel_6phase_ppo.py`
Script de replay del low-level entrenado.

Ahora este script:

- recibe un checkpoint `.pt`
- busca automáticamente el `config.yaml`
- reconstruye el `env_cfg`
- reconstruye la config del runner
- carga el modelo entrenado
- ejecuta replay
- imprime telemetría
- opcionalmente exporta CSV

---

## Observación del entorno

La observación del low-level actual incluye:

- posiciones articulares
- velocidades articulares
- velocidad lineal de la base
- velocidad angular de la base
- gravedad proyectada
- altura del cuerpo
- `roll/pitch`
- comando rico actual
- acciones previas
- error de tracking en `vx`
- error de tracking en `wz`

Si el robot usa **18 joints actuados** (6 patas × 3 joints), la dimensión observacional actual queda aproximadamente en:

```python
18 + 18 + 3 + 3 + 3 + 1 + 2 + 7 + 10 + 1 + 1 = 67
```

Es decir:

```python
observation_space ≈ 67
```

> Esto reemplaza la descripción antigua de `54`, que ya no corresponde al estado actual del entorno.

---

## Reward actual

La reward del low-level está centrada en locomoción robusta y seguimiento de comando.

### Componentes principales

#### Tracking
- `r_track_vx`
- `r_track_wz`
- `r_track_vx_l1`
- `r_track_wz_l1`

Se usan tanto términos exponenciales como penalización explícita del error.

#### Estabilidad y postura
- `r_tilt`
- `r_upright`
- `r_ang_stab`
- `r_body_slip`

#### Altura corporal
- penalización por salirse de la banda
- bonus por permanecer dentro de la banda
- bonus por mantenerse cerca del centro de la banda

#### Regularización
- penalización por cambio brusco de acciones
- penalización por falta de suavidad articular
- penalización por aceleración articular
- penalización proxy de energía

#### Seguridad / fallos
- caída dura
- contacto de base
- timeout por permanecer fuera de la banda de altura
- orientación inválida
- lateralidad excesiva

#### Sesgo por gait
- bonus de velocidad en tripod
- bonus de suavidad en ripple
- bonus de estabilidad en wave
- penalización por cambio abrupto de gait

---

## Métricas de tracking expuestas

El entorno actual puede exponer métricas derivadas del bloque de tracking, por ejemplo:

- `tracking_exp`
- `tracking_l1`
- `tracking_total`

La recomendación actual es usar:

```python
tracking_total
```

como métrica para seleccionar:

```text
best_tracking.pt
```

porque representa mejor el bloque total de seguimiento realmente usado en la reward.

---

## Curriculum actual

El entorno incorpora un **curriculum mixto**.

### Buckets
- `easy`
- `medium`
- `hard`

### Qué cambia con el curriculum
Dependiendo del progreso del entrenamiento, el entorno modifica gradualmente:

- máximo `vx`
- máximo `wz`
- rango de `step_h`
- rango de `step_l`
- rango de `clearance`
- magnitud de `gait_mix`
- límites de altura
- tolerancia lateral
- límites de roll/pitch
- pesos de reward

### Muestreo de gaits
Según el bucket y el progreso, el entorno puede habilitar progresivamente:

- primero locomoción más simple
- luego tripod / ripple
- luego wave y combinaciones más difíciles

---

## Debug row y telemetría

El entorno guarda una estructura de debug por entorno (`get_debug_row(env_id)`), que puede incluir valores como:

- `vx_cmd`
- `wz_cmd`
- `step_h`
- `step_l`
- `clearance`
- `gait_id`
- `gait_mix`
- `freq_hz`
- `vx_meas`
- `wz_meas`
- `curriculum`
- `curriculum_bucket`
- algunas acciones del policy
- métricas de tracking
- reward total
- errores de seguimiento

Esto se usa tanto para inspección como para logging en replay.

---

## Requisitos

- Isaac Lab instalado y funcionando
- `rsl-rl-lib >= 3.0.1`
- robot USD del hexápodo disponible
- imports absolutos correctos desde el paquete del proyecto

Asegúrate de que el path del USD esté convertido a `str(...)` en la configuración del robot.

Ejemplo:

```python
HEXAPOD_USD_PATH = str(PROJECT_ROOT / "CustomHexapod" / "hexapod_camera.usd")
```

---

## Entrenamiento

### Comando básico

```bash
./isaaclab.sh -p source/fusion_hexapod/hiercherical_controller/train/train_lowlevel_6phase_ppo.py \
  --num_envs 24 \
  --max_iterations 2000 \
  --seed 42 \
  --device cuda:0 \
  --tracking_key tracking_total
```

### Parámetros útiles

- `--num_envs`: número de entornos paralelos
- `--max_iterations`: iteraciones PPO
- `--seed`: seed global
- `--device`: `cuda:0`, `cuda:1` o `cpu`
- `--log_dir`: directorio base de logs
- `--experiment_name`: nombre del experimento
- `--run_name`: sufijo opcional del run
- `--logger`: `tensorboard`, `wandb`, `neptune`
- `--tracking_key`: métrica usada para elegir `best_tracking.pt`
- `--tracking_candidates`: fallback de claves si no se define `tracking_key`
- `--tracking_reduction`: normalmente `mean`
- `--save_last_every_iters`: frecuencia de guardado de `last.pt`
- `--checkpoint_poll_s`: cada cuánto revisar si corresponde guardar checkpoints
- `--headless`: correr sin viewer si aplica
- otros args de `AppLauncher`

---

## Archivos generados por el train

Cada run guarda algo como:

```text
run_dir/
├── config.yaml
├── checkpoints/
│   ├── config.yaml
│   ├── best_reward.pt
│   ├── best_tracking.pt
│   ├── last.pt
│   └── final.pt
```

### Qué significa cada checkpoint

- `best_reward.pt`: mejor política según retorno medio de episodio
- `best_tracking.pt`: mejor política según métrica de tracking elegida
- `last.pt`: checkpoint periódico
- `final.pt`: último checkpoint al terminar entrenamiento

---

## `config.yaml`

El `train` guarda automáticamente un `config.yaml` con:

- metadata del run
- versión de `rsl-rl-lib`
- rutas del run
- clase del entorno
- clase del `env_cfg`
- snapshot del `env_cfg`
- configuración completa del runner
- configuración de tracking
- configuración de checkpointing
- argumentos CLI usados

La idea es que el replay pueda reconstruir el experimento sin depender de parámetros hardcodeados.

---

## Replay

### Comando básico

```bash
./isaaclab.sh -p source/fusion_hexapod/hiercherical_controller/train/replay_lowlevel_6phase_ppo.py \
  --checkpoint /workspace/isaaclab/source/fusion_hexapod/logs/hexapod_lowlevel_6phase_rslrl_tracking_v1/2026-03-13_12-00-00/checkpoints/best_reward.pt \
  --steps 5000 \
  --device cuda:0
```

### Replay del mejor por tracking

```bash
./isaaclab.sh -p source/fusion_hexapod/hiercherical_controller/train/replay_lowlevel_6phase_ppo.py \
  --checkpoint /workspace/isaaclab/source/fusion_hexapod/logs/hexapod_lowlevel_6phase_rslrl_tracking_v1/2026-03-13_12-00-00/checkpoints/best_tracking.pt \
  --steps 5000 \
  --device cuda:0
```

### Parámetros útiles del replay

- `--checkpoint`: ruta al checkpoint
- `--config`: ruta manual a `config.yaml` si no quieres autodetección
- `--num_envs`: override opcional
- `--steps`: cantidad de pasos de replay
- `--seed`: override opcional
- `--print_every`: frecuencia de impresión en consola
- `--csv_path`: ruta de exportación CSV
- `--manual_reset_on_done`: reset manual si quieres controlarlo explícitamente
- `--device`: dispositivo
- args de `AppLauncher`

---

## Qué imprime el replay

El replay puede imprimir una tabla con columnas como:

- `reward`
- `tracking_metric`
- `vx_cmd` / `vx_meas`
- `wz_cmd` / `wz_meas`
- `gait_id`
- `gait_mix`
- `freq_hz`
- `step_h`
- `step_l`
- `clearance`
- acciones del PPO

Esto sirve para verificar si la política realmente sigue bien los comandos y cómo se comporta el locomotor.

---

## Qué deberías ver aprender

Con este low-level, lo esperable es que aprenda:

- avanzar a distintas velocidades
- girar izquierda/derecha
- cambiar altura del paso
- cambiar longitud del paso
- sostener una banda de altura corporal
- mantener estabilidad en roll/pitch
- cambiar de gait
- responder mejor a curriculum progresivo
- seguir mejor `vx_cmd` y `wz_cmd`

Todavía **no** debería aprender:

- navegación global a un objetivo
- evitación de obstáculos con percepción
- planificación de trayectoria
- decisión táctica de alto nivel

Eso queda para el **high-level policy**.

---

## Diferencia entre best por reward y best por tracking

### `best_reward.pt`
Selecciona la política que mejor optimiza la reward completa del entorno.

Útil si quieres una política más balanceada entre:

- tracking
- estabilidad
- suavidad
- altura
- regularización

### `best_tracking.pt`
Selecciona la política que mejor sigue la métrica de tracking elegida.

Útil si quieres priorizar específicamente:

- seguimiento de `vx_cmd`
- seguimiento de `wz_cmd`
- calidad locomotora orientada a tracking

En general:

- usa `best_reward.pt` como checkpoint base
- usa `best_tracking.pt` para comparar locomoción pura de seguimiento

---

## Estado actual del proyecto

Esta versión del framework low-level deja listo el proyecto para:

- locomoción low-level reusable
- experimentos con tripod / ripple / wave
- comparación entre políticas por reward vs tracking
- replays reproducibles
- integración futura con un high-level policy
- extensiones de navegación jerárquica
- aprendizaje continuo con curriculum

---

## Próximos pasos sugeridos

1. estabilizar una versión base con `best_reward.pt`
2. comparar contra `best_tracking.pt`
3. medir tracking real con CSV de replay
4. integrar comandos high-level
5. añadir terreno más complejo / perturbaciones
6. conectar percepción o navegación high-level
