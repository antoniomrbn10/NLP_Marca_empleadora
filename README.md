# Diagnóstico de marca empleadora: In-N-Out Burger vs. competidores

Análisis de reseñas de Glassdoor con análisis de sentimiento (Transformers) y *topic modeling* (BERTopic) para identificar las fortalezas y áreas de mejora de In-N-Out Burger como empleador.

## Objetivo

Responder a un encargo de Recursos Humanos: qué valoran y de qué se quejan los empleados de In-N-Out, y cómo se compara con **Wendy's, Sonic Drive-In, Jack in the Box y Shake Shack**, que compiten por un perfil de talento similar.

## Datos

| Empresa | Reseñas | Rating medio |
|---|---:|---:|
| In-N-Out Burger | 2.708 | 4,29 |
| Shake Shack | 1.067 | 3,6 |
| Wendy's | 6.660 | 3,3 |
| Jack in the Box | 1.593 | 3,3 |
| Sonic | 3.516 | 3,1 |
| **Total** | **15.544** | |

- **Periodo:** julio de 2018 a abril de 2023.
- **Fichero de entrada:** `mis_5_empresas.parquet` (no incluido en el notebook).
- **Columnas utilizadas:** `firm`, `date_review`, `current`, `overall_rating`, `recommend`, `pros`, `cons`.
- **Muestreo:** el EDA usa todas las reseñas. Los modelos de NLP usan 1.000 por empresa (semilla 42).

## Metodología

1. **Preparación:** separación de situación laboral y antigüedad, y marcado de textos sin contenido (*"None"*, *"no cons"*).
2. **EDA:** rating, recomendación, empleados actuales frente a antiguos y evolución anual.
3. **Sentimiento:** `distilbert-base-uncased-finetuned-sst-2-english`, usado solo como control de calidad.
4. **Topics:** dos modelos BERTopic (pros y contras) comunes a las cinco empresas, con embeddings `all-MiniLM-L6-v2`, UMAP y HDBSCAN.
5. **Categorización:** agrupación de los topics en 10 categorías de negocio mediante palabras clave y reglas revisadas a mano.
6. **Comparación:** balance neto por categoría (% en pros − % en contras), con intervalos de confianza al 95 % por *bootstrap* (300 iteraciones) y análisis de robustez.
7. **Priorización:** matriz que cruza el peso en los contras con la desventaja frente a los competidores.

## Resultados principales

In-N-Out destaca claramente: solo un **7,8 %** no la recomienda, frente al 22–32 % en los competidores.

El *gap* es la diferencia de balance neto frente a la media de los competidores, en puntos porcentuales (pp).

| Categoría | Gap (pp) | IC 95 % | Lectura |
|---|---:|---|---|
| Compensación y beneficios | +19,7 | +16,6 a +22,6 | Principal fortaleza |
| Carrera y formación | +2,0 | +0,3 a +3,8 | Fortaleza leve |
| Carga de trabajo y estrés | −13,0 | −16,2 a −9,6 | Principal debilidad |
| Horarios y conciliación | −6,2 | −9,9 a −2,6 | Debilidad |
| Comida y descuentos | −4,5 | −7,4 a −2,0 | Debilidad relativa |
| Trabajo sencillo y primer empleo | −3,0 | −4,0 a −2,1 | Debilidad relativa |

Las diferencias en dirección, equipo y ambiente, clientes y condiciones físicas no son robustas. Al excluir las reseñas reasignadas a un topic, 9 de las 10 categorías mantienen el signo.

**Matiz importante:** la carga y los horarios son frecuentes en los contras, pero quienes los mencionan no puntúan peor que la media de su empresa. **Dirección y management** es la categoría asociada a la mayor caída de rating (−0,62 puntos), aunque In-N-Out no está peor que sus competidores en ella.

## Recomendaciones

1. **Retención:** formar y evaluar a los mandos intermedios (feedback, trato y favoritismo).
2. **Atracción:** situar salario y beneficios en el centro de la marca empleadora.
3. **Ritmo y horarios:** turnos más previsibles y refuerzo en horas punta.
4. **Antiguos empleados:** explorar un programa de *alumni* y recontratación.

## Cómo ejecutarlo

El notebook está preparado para **Google Colab** (se recomienda GPU).

1. Sube `mis_5_empresas.parquet` a la raíz de tu Google Drive.
2. Abre `Caso_Practico_NLP_InNOut_AntonioMRBN.ipynb` en Colab.
3. Ejecuta las celdas en orden. La primera monta Drive y la segunda instala `bertopic` y `sentence-transformers`.

**En local:** omite la celda que monta Google Drive, coloca el fichero de datos en la carpeta del notebook e instala las dependencias:

```bash
pip install pandas numpy pyarrow matplotlib seaborn torch transformers \
            sentence-transformers bertopic umap-learn hdbscan scikit-learn jupyter
```

El sentimiento se guarda en `sentimiento_cache.parquet`. La caché solo comprueba el número de filas, así que bórrala si cambias los datos o la muestra.

## Limitaciones

- Las reseñas de Glassdoor son voluntarias y no representan a toda la plantilla.
- Se mezclan roles, países y modelos de negocio (locales propios y franquicias).
- Shake Shack pertenece a un segmento distinto (*fast casual*).
- BERTopic asigna un único topic por reseña, aunque esta mencione varios temas.
- La categorización incluye decisiones manuales.
- Las asociaciones observadas no demuestran causalidad.
- Las versiones de las librerías no están fijadas, por lo que los topics pueden variar entre ejecuciones.

## Autor
Antonio Miguel Rodríguez Basilico Narducci

