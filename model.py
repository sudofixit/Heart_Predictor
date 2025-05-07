# model.py (Enhanced Version)
from pycaret.classification import *
from process_data import load_and_preprocess_target

# Load and preprocess data
df = load_and_preprocess_target('cleaned_heart_final_encoded.csv', 'target')

# Setup explicitly handling class imbalance (SMOTE)
clf_setup = setup(data=df, target='target',
                  session_id=123,
                  use_gpu=False,
                  fix_imbalance=True, # Apply SMOTE
                  verbose=True, # For transparency of steps
                  train_size=0.8, # Proper training/testing split
                  normalize=True, # Normalization helps many algorithms
                  normalize_method='zscore',
                  remove_multicollinearity=True,
                  fold=10)

# Choose top 3 performing models explicitly
top3 = compare_models(n_select=3)

# Fine-tune these top models
tuned_top3 = [tune_model(i) for i in top3]

# Create stacked ensemble from tuned models
stacked_model = stack_models(estimator_list=tuned_top3)

# Finalize model training on entire dataset
final_model = finalize_model(stacked_model)

# Save your finalized robust model
save_model(final_model, 'best_classification_model')

print("✅ Model fine-tuning and saving completed successfully.")
