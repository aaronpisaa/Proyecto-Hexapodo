# Fusion Hexapod - Low-Level Locomotion

Este low-level queda enfocado como primitiva de locomocion: caminar, girar y levantar mas o menos las patas segun comandos simples que luego puede entregar un high-level.

## Estado Actual

- CPG de 6 fases, una fase por pata.
- Patron base fijo tipo ripple.
- Sin `gait_id`.
- Sin `gait_mix`.
- Sin seleccion explicita de tripod/ripple/wave.
- PPO low-level modula el CPG con acciones residuales.
- Observacion compacta, sin `joint_pos` ni `joint_vel`.

La idea es que el CPG entregue una marcha base estable y que la policy aprenda ajustes pequenos de frecuencia, amplitud, acoplamiento y fase.

## Comando Low-Level

El comando rico ahora tiene 5 dimensiones:

```python
[vx_cmd, wz_cmd, step_height, step_length, clearance]
```

Campos:

- `vx_cmd`: velocidad lineal deseada hacia delante.
- `wz_cmd`: velocidad angular deseada para girar.
- `step_height`: altura base del paso.
- `step_length`: longitud base de zancada.
- `clearance`: margen extra para levantar la pata en terreno irregular.

Esto deja al high-level con una interfaz fisica simple: avanzar, girar, levantar mas/menos y ajustar zancada.

## Accion Low-Level

La accion de la policy mantiene 10 dimensiones:

```python
[d_freq, d_step_len, d_step_h, d_k, dphi_1, dphi_2, dphi_3, dphi_4, dphi_5, dphi_6]
```

Campos:

- `d_freq`: ajuste residual de frecuencia.
- `d_step_len`: ajuste residual de longitud.
- `d_step_h`: ajuste residual de altura.
- `d_k`: ajuste residual del acoplamiento del CPG.
- `dphi_1 ... dphi_6`: sesgos residuales de fase por pata.

Los sesgos de fase estan escalados pequeno al inicio:

```python
dphi = 0.10 * action
```

Esto evita que la policy destruya el patron base durante las primeras etapas de entrenamiento.

## CPG Base

El CPG usa ripple fijo:

```python
psi_mirror = 0.75 * pi
psi_chain = 0.45 * pi
```

No hay mezcla continua de gait. Si emerge algo parecido a tripod, deberia aparecer como deformacion aprendida mediante `dphi`.

## Observacion

La observacion low-level queda en 37 dimensiones:

```python
root_lin_vel_b      # 3
root_ang_vel_b      # 3
projected_gravity   # 3
body_z              # 1
cpg_clock_sin       # 6, sin(phi_1..phi_6)
cpg_clock_cos       # 6, cos(phi_1..phi_6)
curr_cmd            # 5
prev_actions        # 10
```

Total:

```python
3 + 3 + 3 + 1 + 6 + 6 + 5 + 10 = 37
```

Se removieron:

- `joint_pos`
- `joint_vel`
- `roll_pitch`
- errores explicitos `vx_err` / `wz_err`
- comandos de gait

Motivo: con CPG + mapper, la policy no controla joints directamente. El clock por pata le dice en que parte del ciclo esta cada pierna, algo importante porque la accion incluye sesgos residuales `dphi_1..dphi_6`.

## Reward

La reward queda centrada en locomocion:

- tracking de `vx_cmd`
- tracking de `wz_cmd`
- mantener el cuerpo derecho
- mantener altura corporal dentro de banda
- evitar velocidad lateral
- evitar roll/pitch rates altos
- evitar contacto de base
- suavidad de acciones
- suavidad/aceleracion de targets articulares
- penalizacion energetica aproximada

Se eliminaron los terminos asociados a gait:

- cambio de gait
- bonus tripod
- bonus ripple
- bonus wave

## Curriculum

El curriculum ahora solo samplea comandos fisicos:

```python
vx_cmd
wz_cmd
step_height
step_length
clearance
```

Ya no samplea:

- `gait_id`
- `gait_mix`
- wave/tripod enable thresholds

Para terreno inestable, el curriculum deberia crecer principalmente en:

- `clearance`
- `step_height`
- `wz_cmd`
- rango de velocidades
- dificultad del terreno cuando se agregue

## Archivos Principales

```text
hiercherical_controller/
├── controller/
│   ├── cpg6.py
│   ├── gait_adapter_6phase.py
│   └── mapper.py
├── envs/
│   ├── hexapod_lowlevel_6phase_env.py
│   └── hexapod_lowlevel_6phase_env_cfg.py
└── train/
    ├── train_rsl_lowlevel_6phase_ppo.py
    ├── replay_rsl_lowlevel_6phase.py
    └── replay_lowlevel_6phase.py
```

## TODO

- Reentrenar desde cero: los checkpoints anteriores no son compatibles con la observacion de 37 dims.
- Validar si el clock por pata mejora la marcha y el giro en replay.
- Si la recuperacion ante tropiezos es pobre, probar agregar `joint_pos` y subir observacion a 55 dims.
- Si la marcha queda demasiado rigida, subir `dphi` de `0.10` a `0.15` o `0.20`.
- Renombrar archivos `6phase` solo si se quiere limpiar nomenclatura; internamente sigue siendo 6 fases, aunque ya no hay 3 gaits.
