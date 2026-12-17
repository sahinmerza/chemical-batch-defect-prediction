# Deep Learning (TensorFlow/Keras): Predicting Off-Spec Batches Before Final Lab Testing

**Stream:** Chemical  |  **Task type:** Classification


## Background

Rivergate Refining wants to catch quality issues earlier in production. The quality team needs a model that predicts whether a batch will be `spec_status` (OffSpec/InSpec) using recipe data and in-process sensor/lab readings, before the final release test.

## Your Deliverable

Build a deep learning classification model (feedforward neural network in tensorflow.keras) predicting `spec_status` (OffSpec/InSpec) for each batch using the batch recipe data, reactor sensor logs, and in-process lab tests.

## Files Provided

- `batch_recipe.csv`
- `reactor_sensor_logs.csv`
- `in_process_lab_tests.csv`
- `spec_status_labeled.csv`
- `spec_status_to_predict.csv`

All tables that share the `batch_id` column can be joined on it. Not every
file is already clean or already in the shape you need -- inspect each one
before you start modeling.

Predictions are required for every `batch_id` listed in the
`*_to_predict.csv` file (these entities have no label in the training data).

## Suggested Steps

1. Inspect `batch_recipe`, `reactor_sensor_logs`, `in_process_lab_tests`; find shared key `batch_id`.
2. Aggregate sensor and lab test data per batch.
3. Merge aggregated features with `batch_recipe` on `batch_id`.
4. Handle missing values and outliers in temp_variance readings.
5. Encode categorical columns (product_grade, supplier, line_id).
6. Min-max normalize numeric features before modeling.
7. One-hot encode (or embed) categorical columns; keep numeric and categorical features separate until they enter the network.
8. Design a feedforward neural network (MLP) using tensorflow.keras (e.g. tf.keras.Sequential or the Functional API): at least 2 hidden layers, ReLU (or similar) activations, and an output layer suited to the task (linear for regression, sigmoid for binary classification).
9. Compile the model with an appropriate loss (mse/mae for regression, binary_crossentropy for classification) and optimizer (e.g. Adam), using tensorflow.keras.
10. Use tf.keras.layers.Dropout and/or BatchNormalization between hidden layers to control overfitting.
11. Hold out a validation split (model.fit(..., validation_split=...) or a separate validation set) and use tf.keras.callbacks.EarlyStopping on validation loss.
12. Plot training vs. validation loss curves (from history.history) across epochs and include them in your report.
13. Briefly compare your tensorflow.keras model's performance against a simple baseline (linear/logistic regression) on the same features.
14. Report precision/recall and discuss which class matters more to catch and why.

## Notes

- At minimum, apply min-max normalization to your numeric features before
  modeling; you're welcome to also explore standardization and compare.
- Document your merge keys, cleaning decisions, and any assumptions in your
  submission.
