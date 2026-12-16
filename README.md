# fde-soporte-pedidos

Motor LLM para consultas de pedidos, cambios y devoluciones de TiendaSur.
Valida entrada y salida con Pydantic y mide tokens, costo y latencia.

## Cómo correrlo

Requiere Python 3.10 o superior y una clave de Gemini (Google AI Studio).

```bash
git clone <URL-del-repo>
cd fde-soporte-pedidos
pip install -r requirements.txt
cp .env.example .env      # completar GEMINI_API_KEY
```

Una consulta:

```bash
python src/motor.py "¿Dónde está mi pedido?" --id TS-004521
```

Las 5 consultas de medición:

```bash
python src/motor.py --lote consultas.json --csv resultados/mediciones.csv
```

Caso con error (prompt que no pide JSON):

```bash
python src/motor.py "Quiero cambiar el talle de mi remera." --id TS-004521 --prompt prompts/prompt_malo.txt
```

## Estructura

- `src/motor.py`: contrato, llamada al modelo, métricas y manejo de errores
- `prompts/sistema_clasificacion.txt`: prompt de sistema (versión 1, 09/12/2026)
- `prompts/prompt_malo.txt`: solo para demostrar el manejo de errores
- `consultas.json`: consultas de medición
