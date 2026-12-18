// All report numbers are derived from the machine-readable summaries the
// pipeline already emits:
//   outputs/results_summary.json
//   outputs/xai/xai_summary.json
//   outputs/xai/bonus/bonus_summary.json
//   outputs/xai/bonus/statistical_validation.json
// Embedding them here keeps the dashboard fully static and deployable anywhere.

export const CLASS_NAMES = ['COVID', 'Normal', 'Viral Pneumonia']

export const CLASS_COLORS = {
  COVID: '#e63946',
  Normal: '#2a9d8f',
  'Viral Pneumonia': '#e9c46a',
}

export const MODEL_COLORS = {
  'ResNet-CNN': '#e63946',
  ViT: '#457b9d',
}

export const META = {
  title: 'COVID-19 Report Analyser',
  subtitle: 'Chest X-Ray Classification & Explainability',
  device: 'CPU',
  epochs: 20,
  imageSize: '224×224',
  task: '3-class chest X-ray classification',
  dataset: 'COVID-19 Radiography dataset (COVID / Normal / Viral Pneumonia)',
  trainSamples: 145 * 3,
}

export const CLASSIFICATION = {
  'ResNet-CNN': {
    accuracy: 0.9655,
    precision: 0.9657,
    recall: 0.9655,
    f1: 0.9654,
    perClass: [
      { label: 'COVID', precision: 0.98, recall: 0.94, f1: 0.96, support: 145 },
      { label: 'Normal', precision: 0.96, recall: 0.96, f1: 0.96, support: 145 },
      { label: 'Viral Pneumonia', precision: 0.96, recall: 0.99, f1: 0.98, support: 145 },
    ],
  },
  ViT: {
    accuracy: 0.8161,
    precision: 0.8232,
    recall: 0.8161,
    f1: 0.8095,
    perClass: [
      { label: 'COVID', precision: 0.74, recall: 0.88, f1: 0.8, support: 145 },
      { label: 'Normal', precision: 0.86, recall: 0.61, f1: 0.71, support: 145 },
      { label: 'Viral Pneumonia', precision: 0.86, recall: 0.97, f1: 0.91, support: 145 },
    ],
  },
}

// Explainability metrics. direction: 1 = higher is better, -1 = lower is better.
export const XAI_METRICS = [
  { key: 'insertion', label: 'Insertion AUC', direction: 1, help: 'Confidence recovered as pixels are revealed — higher is better.' },
  { key: 'deletion', label: 'Deletion AUC', direction: -1, help: 'Confidence lost when key pixels are removed — lower is better.' },
  { key: 'aopc', label: 'AOPC', direction: 1, help: 'Average drop in confidence as top-k pixels are removed — higher is better.' },
  { key: 'entropy', label: 'Entropy', direction: -1, help: 'Concentration of the saliency distribution — lower is better.' },
]

export const XAI = {
  'ResNet-CNN': {
    GradCAM: { insertion: 0.6706, deletion: 0.6039, aopc: 0.3068, entropy: 10.1621 },
    IntGrad: { insertion: 0.5114, deletion: 0.3979, aopc: 0.5127, entropy: 10.2912 },
    'Grad×Input': { insertion: 0.4995, deletion: 0.4736, aopc: 0.437, entropy: 10.2327 },
  },
  ViT: {
    Rollout: { insertion: 0.5896, deletion: 0.4612, aopc: 0.2529, entropy: 10.511 },
    RawAttn: { insertion: 0.5334, deletion: 0.6397, aopc: 0.0742, entropy: 10.6061 },
    IntGrad: { insertion: 0.7115, deletion: 0.4614, aopc: 0.2527, entropy: 10.1869 },
  },
}

export const XAI_METHODS = {
  'ResNet-CNN': {
    GradCAM: 'Weights the last conv-layer feature maps by their class gradients and upsamples to image resolution.',
    IntGrad: 'Integrated Gradients — integrates gradients along a path from a zero baseline to the input (Captum).',
    'Grad×Input': 'Element-wise product of input activations and input gradients — a fast saliency baseline.',
  },
  ViT: {
    Rollout: 'Multiplies attention matrices across all transformer layers, adding the identity (residual) at each step.',
    RawAttn: 'Reads the CLS-token attention directly from the final transformer block only.',
    IntGrad: 'Same model-agnostic Integrated Gradients, applied to the ViT input pixel space.',
  },
}

// Bonus: novel evaluation metrics (CWSC, SSI) and the novel ViT method (GGAF).
export const BONUS_METHODS = {
  'ResNet-CNN': {
    GradCAM: { cwsc: 0.176, ssi: 0.5294 },
    IntGrad: { cwsc: 0.6847, ssi: 0.5493 },
    'Grad×Input': { cwsc: 0.8409, ssi: 0.5753 },
  },
  ViT: {
    Rollout: { cwsc: 0.4603, ssi: 0.424 },
    RawAttn: { cwsc: 0.201, ssi: 0.3542 },
    IntGrad: { cwsc: 0.659, ssi: 0.5692 },
    GGAF: { cwsc: 0.4606, ssi: 0.4243 },
  },
}

export const BONUS_METRICS = [
  { key: 'cwsc', label: 'CWSC', direction: 1, help: 'Confidence-Weighted Saliency Consistency — robustness under input noise. Higher is better (range −1 to 1).' },
  { key: 'ssi', label: 'SSI', direction: 1, help: 'Spatial Selectivity Index (Gini) — spatial focus quality. Higher is better; clinical ideal ≈ 0.6–0.85.' },
]

export const STATISTICAL_VALIDATION = {
  bonferroniAlpha: 0.0025,
  nComparisons: 20,
  note: 'Wilcoxon signed-rank test with Bonferroni correction.',
  rows: [
    // ResNet-CNN — IntGrad as the reference method
    { model: 'ResNet-CNN', comparison: 'IntGrad vs GradCAM', metric: 'CWSC', p: 0.0625, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs Grad×Input', metric: 'CWSC', p: 0.0312, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs GradCAM', metric: 'SSI', p: 0.8438, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs Grad×Input', metric: 'SSI', p: 0.3125, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs GradCAM', metric: 'Ins AUC', p: 0.0625, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs Grad×Input', metric: 'Ins AUC', p: 0.8438, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs GradCAM', metric: 'AOPC', p: 0.2188, significant: false },
    { model: 'ResNet-CNN', comparison: 'IntGrad vs Grad×Input', metric: 'AOPC', p: 0.2188, significant: false },
    // ViT — GGAF as the novel reference method
    { model: 'ViT', comparison: 'GGAF vs Rollout', metric: 'CWSC', p: 0.4375, significant: false },
    { model: 'ViT', comparison: 'GGAF vs RawAttn', metric: 'CWSC', p: 0.0312, significant: false },
    { model: 'ViT', comparison: 'GGAF vs IntGrad', metric: 'CWSC', p: 0.0312, significant: false },
    { model: 'ViT', comparison: 'GGAF vs Rollout', metric: 'SSI', p: 0.125, significant: false },
    { model: 'ViT', comparison: 'GGAF vs RawAttn', metric: 'SSI', p: 0.1562, significant: false },
    { model: 'ViT', comparison: 'GGAF vs IntGrad', metric: 'SSI', p: 0.0312, significant: false },
    { model: 'ViT', comparison: 'GGAF vs Rollout', metric: 'Ins AUC', p: 0.875, significant: false },
    { model: 'ViT', comparison: 'GGAF vs RawAttn', metric: 'Ins AUC', p: 0.1562, significant: false },
    { model: 'ViT', comparison: 'GGAF vs IntGrad', metric: 'Ins AUC', p: 0.0312, significant: false },
    { model: 'ViT', comparison: 'GGAF vs Rollout', metric: 'AOPC', p: 0.875, significant: false },
    { model: 'ViT', comparison: 'GGAF vs RawAttn', metric: 'AOPC', p: 0.2188, significant: false },
    { model: 'ViT', comparison: 'GGAF vs IntGrad', metric: 'AOPC', p: 1.0, significant: false },
  ],
}

// Figures rendered from the pre-generated PNGs copied into public/assets.
export const FIGURES = {
  classification: [
    { id: 'training_curves', title: 'Training Curves', caption: 'Train/val loss and accuracy over epochs for both models.' },
    { id: 'confusion_matrices', title: 'Confusion Matrices', caption: 'Normalised confusion matrices with raw counts, per model.' },
    { id: 'metrics_comparison', title: 'Model Comparison', caption: 'Accuracy, precision, recall and F1 side by side.' },
    { id: 'per_class_f1', title: 'Per-Class F1', caption: 'F1 score for COVID, Normal and Viral Pneumonia.' },
  ],
  xai: [
    { id: 'cnn_qualitative', title: 'CNN Saliency (Qualitative)', caption: 'Original · GradCAM · IntGrad · Grad×Input for test samples.' },
    { id: 'vit_qualitative', title: 'ViT Saliency (Qualitative)', caption: 'Original · Rollout · Raw Attention · IntGrad for test samples.' },
    { id: 'insertion_deletion_curves', title: 'Insertion / Deletion Curves', caption: 'Average insertion and deletion curves per method per model.' },
    { id: 'aopc_curves', title: 'AOPC Curves', caption: 'Running-mean AOPC perturbation curves.' },
    { id: 'entropy_comparison', title: 'Entropy Comparison', caption: 'Distribution of saliency entropy per method.' },
    { id: 'summary_bar', title: 'Summary (Bar)', caption: 'All 4 metrics × all methods × both models.' },
    { id: 'summary_radar', title: 'Summary (Radar)', caption: 'Normalised scores across the 4 evaluation axes.' },
  ],
  bonus: [
    { id: 'cwsc_ssi_comparison', title: 'CWSC & SSI Comparison', caption: 'Novel metrics for every method across both models.' },
    { id: 'all_metrics_heatmap', title: 'All-Metrics Heatmap', caption: 'Method × metric heatmap, normalised per column.' },
    { id: 'metric_correlation', title: 'Metric Correlation', caption: 'Spearman correlation between all metric pairs.' },
    { id: 'cwsc_stability_curves', title: 'CWSC Stability Curves', caption: 'Per-sample CWSC scores per method.' },
    { id: 'statistical_significance', title: 'Statistical Significance', caption: 'Wilcoxon signed-rank tests with Bonferroni correction.' },
    { id: 'ggaf_qualitative', title: 'GGAF Qualitative', caption: 'Gradient-Guided Attention Fusion vs existing ViT methods.' },
  ],
}

export const FIGURE_PATH = (id) => `./assets/${id}.png`
