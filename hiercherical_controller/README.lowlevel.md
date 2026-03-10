# Fusion Hexapod – Low-Level Locomotion con CPG de 6 fases

Este proyecto implementa un pipeline de locomoción para un hexápodo en Isaac Lab usando:

- **CPG de 6 fases independientes** (una fase por pata)
- **Mapper estructurado** para convertir fase + amplitudes en targets articulares
- **PPO low-level** con `skrl`
- soporte para futura **navegación jerárquica** mediante comandos ricos

La idea es entrenar primero un **controlador low-level** que aprenda a ejecutar correctamente comandos locomotores, para luego conectar un **high-level policy** que decida hacia dónde ir, cómo girar, qué altura de paso usar y qué tipo de gait conviene.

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
│   ├── gait_command.py
│   ├── gait_adapter_6phase.py
│   └── mapper2.py
├── envs/
│   ├── __init__.py
│   ├── hexapod_lowlevel_6phase_env.py
│   └── hexapod_lowlevel_6phase_env_cfg.py
├── train/
│   ├── __init__.py
│   ├── train_lowlevel_6phase_ppo.py
│   └── replay_lowlevel_6phase.py
└── utils/
    ├── __init__.py
    └── paths.py
```

---

## Qué aprende el low-level

El **low-level PPO** no navega hacia objetivos globales todavía. Su trabajo es aprender a **ejecutar bien** comandos locomotores ricos.

### Comandos ricos esperados

```python
[vx_cmd, wz_cmd, step_height, step_length, clearance, gait_mix]
```

Donde:

- `vx_cmd`: velocidad deseada hacia delante
- `wz_cmd`: velocidad angular deseada (giro)
- `step_height`: altura base del paso
- `step_length`: longitud base del paso
- `clearance`: altura extra útil para obstáculos
- `gait_mix`: sesgo entre tripod / ripple / wave

### Acciones del PPO low-level

En la versión de 6 fases, el PPO modula el locomotor con acciones continuas tipo:

- ajuste de frecuencia
- ajuste de longitud de paso
- ajuste de altura de paso
- ajuste de acoplamiento
- sesgo de fase por pata

Con eso el low-level puede aprender a:

- avanzar a distintas velocidades
- girar a izquierda y derecha
- cambiar altura y longitud del paso
- estabilizar el cuerpo
- modificar el patrón de marcha según `gait_mix`

---

## Requisitos

- Isaac Lab instalado y funcionando
- `skrl` para PPO
- robot USD del hexápodo disponible
- imports absolutos desde `fusion_hexapod`

Asegúrate de que el path del USD esté convertido a `str(...)` en la configuración del robot.

Ejemplo:

```python
HEXAPOD_USD_PATH = str(PROJECT_ROOT / "CustomHexapod" / "hexapod_camera.usd")
```

---

## Descripción de módulos

### `assets/hexapod_cfg.py`
Configura el robot en Isaac Lab:

- path al USD
- propiedades físicas
- actuadores
- estado inicial

### `controller/mapper2.py`
Convierte:

```python
(x, y, A1, A2, A3)
```

a:

```python
(hip, knee, ankle)
```

Mantiene una secuencia estructurada dentro del ciclo:

1. lift
2. forward swing
3. touchdown
4. stance push

### `controller/cpg6.py`
Implementa un **CPG de 6 fases**:

- una fase por pata
- acoplamiento entre patas
- transición entre gaits vía `gait_mix`

### `controller/gait_adapter_6phase.py`
Traduce:

- comandos ricos
- residuales del PPO

hacia:

- frecuencia
- amplitudes `A1`, `A2`, `A3`
- sesgo de fase por pata
- acoplamiento

### `envs/hexapod_lowlevel_6phase_env.py`
Entorno RL low-level que:

- muestrea comandos locomotores
- hace step del CPG
- llama al mapper
- aplica targets articulares
- devuelve observaciones y rewards

### `train/train_lowlevel_6phase_ppo.py`
Script de entrenamiento con PPO usando `skrl`.

### `train/replay_lowlevel_6phase.py`
Script de replay para inspeccionar el comportamiento del low-level entrenado.

---

## Observación del entorno

La observación actual se compone de:

- joint positions
- joint velocities
- velocidad lineal base
- velocidad angular base
- projected gravity
- altura del cuerpo
- roll/pitch
- comando rico actual

La dimensión esperada en la configuración actual es:

```python
observation_space = 54
```

---

## Espacio de acción

La configuración actual para el low-level 6 fases es:

```python
action_space = 10
```

Ajusta este valor si modificas el número de residuales usados por el adapter o por el CPG.

---

## Reward actual

La reward del low-level está centrada en:

- seguimiento de `vx_cmd`
- seguimiento de `wz_cmd`
- estabilidad (roll/pitch)
- penalización lateral
- permanencia en banda de altura
- penalización por caída dura
- suavidad de acciones
- suavidad de joints

Esto hace que el low-level aprenda a **ejecutar locomoción**, no navegación global.

---

## Entrenamiento

### Comando básico

```bash
./isaaclab.sh -p source/fusion_hexapod/train/train_lowlevel_6phase_ppo.py \
  --num_envs 64 \
  --device cuda:0 \
  --headless
```

### Parámetros útiles

- `--num_envs`: número de entornos paralelos
- `--max_iterations`: iteraciones PPO
- `--device`: `cuda:0`, `cuda:1` o `cpu`
- `--checkpoint`: reanudar desde checkpoint
- `--log_dir`: directorio de logs y checkpoints

---

## Replay

### Comando básico

```bash
./isaaclab.sh -p source/fusion_hexapod/train/replay_lowlevel_6phase.py \
  --checkpoint /workspace/isaaclab/source/fusion_hexapod/logs_lowlevel_6phase/checkpoints/best_agent.pt \
  --num_envs 1 \
  --device cuda:0
```

El replay imprime una tabla con valores como:

- `vx_cmd` y `vx_meas`
- `wz_cmd` y `wz_meas`
- `step_height`, `step_length`, `clearance`, `gait_mix`
- `freq_hz`
- acciones del PPO

Esto sirve para verificar si realmente está siguiendo bien los comandos.

---

## Qué deberías ver aprender

Con este low-level, lo esperable es que aprenda:

- avanzar a distintas velocidades
- girar izquierda/derecha
- cambiar altura del paso
- cambiar longitud del paso
- responder al `gait_mix`
- mantener mejor estabilidad

Todavía **no** debería aprender:

- navegación global a un objetivo
- evitación de obstáculos con percepción
- planificación de trayectoria

Eso quedará para el **high-level PPO** después.

---

## Próximo paso: navegación jerárquica

Cuando el low-level esté suficientemente entrenado, el siguiente paso es congelarlo o semi-congelarlo y montar encima un high-level PPO.

Ese high-level observará, por ejemplo:

- objetivo local
- heading al objetivo
- distancia al objetivo
- latente visual de un VAE congelado
- estado resumido del robot

Y producirá justamente los comandos ricos:

```python
[vx_cmd, wz_cmd, step_height, step_length, clearance, gait_mix]
```

que el low-level ya sabrá ejecutar.

---

## Buenas prácticas

- usa imports absolutos tipo `from fusion_hexapod...`
- no mezcles control, entorno y scripts de entrenamiento en la misma carpeta
- mantén el `Mapper` separado del `CPG`
- mantén el low-level reusable y desacoplado del high-level
- usa `usd_path` siempre como `str`
- valida que `observation_space` y `action_space` coincidan exactamente con los tensores reales
- prueba primero con pocos envs y luego escala a 64 o 128

---

## Debug rápido

Si aparece error de shape en observaciones o acciones, revisa:

```python
print(obs.shape)
print(self.cfg.observation_space)
print(self.cfg.action_space)
```

La observación real por entorno debe coincidir exactamente con `observation_space`.

---

## Estado actual del proyecto

Esta versión ya deja listo el proyecto para:

- locomoción low-level reusable
- transición a jerarquía
- experimentos con tripod / ripple / wave
- futura integración con obstáculos y percepción

---

## Licencia / uso interno

Ajusta esta sección según cómo quieras publicar o mantener el proyecto.
