# Fusion Hexapod - High-Level TODO

El high-level queda pendiente de rediseño sobre la nueva interfaz low-level.

## Estado Esperado

El low-level nuevo recibe comandos de 5 dimensiones:

```python
[vx_cmd, wz_cmd, step_height, step_length, clearance]
```

Por lo tanto, el high-level deberia aprender a decidir:

- cuanto avanzar
- cuanto girar
- que altura de paso usar
- que longitud de paso usar
- cuanto clearance pedir ante terreno irregular u obstaculos

## TODO De Adaptacion

- Reentrenar el low-level primero con la observacion de 37 dims, incluyendo clock CPG por pata.
- Confirmar que `lowlevel_observation_space = 37` y `lowlevel_action_space = 10` coincidan con el checkpoint cargado.
- Reentrenar el high-level despues, porque los checkpoints anteriores no son compatibles.
- Rediseñar la reward high-level para progreso hacia objetivo, seguridad ante obstaculos y comandos suaves.
- Revisar la observacion visual/depth antes de conectar VAE.
- Evitar que el high-level aprenda a compensar un low-level inmaduro: primero validar caminata, giro y clearance en replay low-level.

## Nota

El codigo high-level ya emite 5 comandos para no romper la nueva interfaz, pero el diseño de navegacion completa queda como TODO hasta tener un low-level estable.
