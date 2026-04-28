"""

CAE-Bio: Concrete Autoencoder for Cancer Gene Expression

Paper : "Concrete Autoencoders for Differentiable Feature
         Selection and Reconstruction" — Balin, Abid & Zou, ICML 2019
Dataset: TCGA-PANCAN (801 samples × 20531 genes, 5 cancer types)

"""
import os, urllib.request, tarfile, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

#  Config
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
K            = 100        # number of genes to select
NUM_EPOCHS   = 600        # temperature anneals over this many epochs
BATCH_SIZE   = 64
LR           = 1e-3
START_TEMP   = 10.0       # Gumbel-Softmax start temperature (hot = diffuse)
MIN_TEMP     = 0.01       # end temperature (cold = near one-hot)
SEED         = 42
OUTPUT_DIR   = "./cae_outputs"

random.seed(SEED);  np.random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")

# STEP 1 — DOWNLOAD & LOAD TCGA-PANCAN DATASET

DATA_URL  = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
             "/00401/TCGA-PANCAN-HiSeq-801x20531.tar.gz")
TAR_FILE  = "tcga.tar.gz"
DATA_FILE = "TCGA-PANCAN-HiSeq-801x20531/data.csv"
LABEL_FILE= "TCGA-PANCAN-HiSeq-801x20531/labels.csv"

def download_dataset():
    if not os.path.exists(DATA_FILE):
        print("Downloading TCGA-PANCAN dataset (~50 MB)...")
        urllib.request.urlretrieve(DATA_URL, TAR_FILE)
        print("Extracting...")
        with tarfile.open(TAR_FILE, "r:gz") as tar:
            tar.extractall(".")
        print("Dataset ready.\n")
    else:
        print("Dataset already present.\n")

download_dataset()

# Load
X_df = pd.read_csv(DATA_FILE, index_col=0)
y_df = pd.read_csv(LABEL_FILE, index_col=0)

print(f"X shape : {X_df.shape}   (samples × genes)")
print(f"y shape : {y_df.shape}")
print(f"Classes : {y_df.iloc[:,0].value_counts().to_dict()}\n")

# Encode labels
le = LabelEncoder()
y  = le.fit_transform(y_df.iloc[:, 0])
X  = X_df.values.astype(np.float32)
gene_names = list(X_df.columns)

# Scale + split
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X).astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, stratify=y, random_state=SEED)

print(f"Train : {X_train.shape}   Test : {X_test.shape}")
INPUT_DIM = X_train.shape[1]   # 20531

# Build PyTorch dataloaders
train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(X_train))
test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(X_test))
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)


# STEP 2 — CONCRETE SELECTOR LAYER (the core mechanism)

class ConcreteSelector(nn.Module):
    """
    Differentiable feature selector using the Gumbel-Softmax trick.

    Each of the K rows in the logit matrix must converge to a one-hot vector,
    pointing to exactly one input gene. Temperature τ is annealed from
    START_TEMP → MIN_TEMP. At inference (eval mode), argmax gives the exact
    gene index selected — a hard binary mask.

    At inference time, selected_features = X[:, argmax(W, dim=1)]
    Every gene NOT selected contributes EXACTLY zero to the output.
    This is true architectural selection, not importance weighting.
    """
    def __init__(self, n_genes: int, k_select: int, temp: float = 10.0):
        super().__init__()
        # Logit matrix: shape [K, G]  (K rows = K genes to select)
        self.logits = nn.Parameter(torch.empty(k_select, n_genes))
        nn.init.xavier_uniform_(self.logits.unsqueeze(0)).squeeze(0)
        self.temp = temp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [batch, n_genes]
        returns : [batch, k_select]  — the K selected gene values
        """
        if self.training:
            # Gumbel noise for stochasticity during training
            gumbel = -torch.log(
                -torch.log(torch.rand_like(self.logits).clamp(1e-8)) + 1e-8)
            weights = F.softmax((self.logits + gumbel) / self.temp, dim=-1)
            # weights : [K, G] — soft, sums to 1 per row
        else:
            # Hard argmax at inference → true one-hot selection
            idx     = self.logits.argmax(dim=-1)           # [K]
            weights = F.one_hot(idx, self.logits.size(-1)).float()

        # weighted sum over genes for each of K selectors
        return x @ weights.T   # [batch, K]

    def get_selected_indices(self) -> np.ndarray:
        """Returns the indices of the K selected genes (inference-time)."""
        return self.logits.argmax(dim=-1).detach().cpu().numpy()

    def anneal(self, epoch: int, total_epochs: int):
        """Exponential decay: START_TEMP → MIN_TEMP over training."""
        frac      = epoch / max(total_epochs - 1, 1)
        self.temp = max(MIN_TEMP, START_TEMP * (MIN_TEMP / START_TEMP) ** frac)

# STEP 3 — FULL CONCRETE AUTOENCODER

class ConcreteAutoencoder(nn.Module):
    """
    Architecture
    ────────────
    Input (20531 genes)
        ↓  ConcreteSelector  [K×G logit matrix + Gumbel-Softmax]
    Selected K genes
        ↓  Decoder  [K → 512 → 256 → 20531]
    Reconstructed full gene expression

    Loss = MSE(x_reconstructed, x_original)

    Key property: ConcreteSelector forces exactly K genes to be selected.
    All other genes contribute zero to the decoder at inference.
    """
    def __init__(self, n_genes: int, k: int):
        super().__init__()
        self.selector = ConcreteSelector(n_genes, k, temp=START_TEMP)
        self.decoder  = nn.Sequential(
            nn.Linear(k, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(256, n_genes)
        )

    def forward(self, x):
        z    = self.selector(x)       # [batch, K]
        x_hat = self.decoder(z)       # [batch, n_genes]
        return x_hat

    def anneal_temp(self, epoch, total_epochs):
        self.selector.anneal(epoch, total_epochs)

    def get_selected_genes(self, gene_names):
        idx  = self.selector.get_selected_indices()
        # Handle duplicates (rare degenerate solutions)
        unique_idx = list(dict.fromkeys(idx.tolist()))
        return unique_idx, [gene_names[i] for i in unique_idx]

# STEP 4 — TRAINING LOOP

def train_cae(k=K, epochs=NUM_EPOCHS, verbose=True):
    model     = ConcreteAutoencoder(INPUT_DIM, k).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn   = nn.MSELoss()

    train_losses, val_losses, temps = [], [], []

    print(f"\n{'─'*55}")
    print(f"Training Concrete Autoencoder   K={k}   epochs={epochs}")
    print(f"{'─'*55}")

    for epoch in range(epochs):
        # ── Anneal temperature 
        model.anneal_temp(epoch, epochs)
        current_temp = model.selector.temp
        temps.append(current_temp)

        # ── Train 
        model.train()
        epoch_loss = 0.0
        for x_batch, target_batch in train_dl:
            x_batch     = x_batch.to(DEVICE)
            target_batch= target_batch.to(DEVICE)
            optimizer.zero_grad()
            x_hat = model(x_batch)
            loss  = loss_fn(x_hat, target_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(x_batch)
        train_loss = epoch_loss / len(train_dl.dataset)

        # ── Validate
        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for x_b, t_b in test_dl:
                x_b = x_b.to(DEVICE)
                t_b = t_b.to(DEVICE)
                val_loss_total += loss_fn(model(x_b), t_b).item() * len(x_b)
        val_loss = val_loss_total / len(test_dl.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
            print(f"  Epoch {epoch:>4}/{epochs}  "
                  f"train_loss={train_loss:.5f}  "
                  f"val_loss={val_loss:.5f}  "
                  f"τ={current_temp:.4f}")

    model.eval()
    return model, train_losses, val_losses, temps

# STEP 5 — EVALUATE: Do selected genes predict cancer type?

def evaluate(model, k):
    model.eval()

    # Get selected gene indices
    selected_idx, selected_gene_names = model.get_selected_genes(gene_names)
    print(f"\nSelected {len(selected_idx)} unique gene indices")
    print(f"First 10 selected genes: {selected_gene_names[:10]}\n")

    # Extract features using selected genes only
    X_train_sel = X_train[:, selected_idx]
    X_test_sel  = X_test[:,  selected_idx]

    # Classifier on CAE-selected genes
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_train_sel, y_train)
    y_pred = rf.predict(X_test_sel)
    acc_cae = accuracy_score(y_test, y_pred)

    # Classifier on random K genes (baseline)
    rand_idx = random.sample(range(INPUT_DIM), k)
    rf_rand  = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_rand.fit(X_train[:, rand_idx], y_train)
    y_pred_rand = rf_rand.predict(X_test[:, rand_idx])
    acc_rand = accuracy_score(y_test, y_pred_rand)

    # Classifier on ALL genes (upper bound)
    rf_all = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_all.fit(X_train, y_train)
    y_pred_all = rf_all.predict(X_test)
    acc_all = accuracy_score(y_test, y_pred_all)

    print("=" * 55)
    print(f"  CAE-selected genes  (K={k})  : {acc_cae:.4f} accuracy")
    print(f"  Random genes        (K={k})  : {acc_rand:.4f} accuracy")
    print(f"  All genes           (K={INPUT_DIM}) : {acc_all:.4f} accuracy")
    print("=" * 55)
    print("\nDetailed report — CAE-selected genes:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    return acc_cae, acc_rand, acc_all, selected_idx, selected_gene_names, y_pred

# STEP 6 HYPERPARAMETER TUNING: vary K

def tune_k(k_values=(20, 50, 100, 200, 500)):
    results = {}
    for k in k_values:
        print(f"\n{'─'*40}")
        print(f"  Tuning K = {k}")
        model_k, _, _, _ = train_cae(k=k, epochs=400, verbose=False)
        model_k.eval()

        idx_k, _ = model_k.get_selected_genes(gene_names)
        X_tr_k = X_train[:, idx_k]
        X_te_k = X_test[:,  idx_k]

        rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
        rf.fit(X_tr_k, y_train)
        acc = accuracy_score(y_test, rf.predict(X_te_k))

        rand_idx = random.sample(range(INPUT_DIM), k)
        rf_r = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
        rf_r.fit(X_train[:, rand_idx], y_train)
        acc_r = accuracy_score(y_test, rf_r.predict(X_test[:, rand_idx]))

        results[k] = {"cae": acc, "random": acc_r}
        print(f"  K={k:>4}  CAE={acc:.4f}  Random={acc_r:.4f}")

    print(f"\n{'K':>6} | {'CAE Acc':>10} | {'Random Acc':>10}")
    print("─" * 32)
    for k, v in results.items():
        print(f"{k:>6} | {v['cae']:>10.4f} | {v['random']:>10.4f}")
    return results

# STEP 7 — PLOTS

def plot_training(train_losses, val_losses, temps, acc_cae, acc_rand, acc_all,
                  k_results, selected_gene_names, y_pred):

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("CAE-Bio: Concrete Autoencoder on TCGA-PANCAN Gene Expression",
                 fontsize=14, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # Plot 1: Loss curves
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(train_losses, label="Train loss", color="#3B6EA5", lw=1.5)
    ax1.plot(val_losses,   label="Val loss",   color="#E06C75", lw=1.5, ls="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("MSE Loss")
    ax1.set_title("Reconstruction Loss")
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

    # Plot 2: Temperature annealing
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(temps, color="#98C379", lw=2)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Temperature τ")
    ax2.set_title("Temperature Annealing")
    ax2.set_yscale("log")
    ax2.axhline(MIN_TEMP, ls="--", color="gray", lw=1, label=f"min τ={MIN_TEMP}")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    # Plot 3: Accuracy comparison bar
    ax3 = fig.add_subplot(gs[0, 2])
    labels_bar = [f"CAE\n(K={K})", f"Random\n(K={K})", f"All genes\n(K={INPUT_DIM})"]
    accs   = [acc_cae, acc_rand, acc_all]
    colors = ["#98C379", "#E06C75", "#61AFEF"]
    bars   = ax3.bar(labels_bar, accs, color=colors, width=0.5, edgecolor="white")
    for bar, acc in zip(bars, accs):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.005,
                 f"{acc:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax3.set_ylim(0, 1.1); ax3.set_ylabel("Accuracy")
    ax3.set_title(f"Cancer Subtype Classification Accuracy")
    ax3.grid(axis="y", alpha=0.3)

    # Plot 4: K tuning 
    ax4 = fig.add_subplot(gs[1, 0])
    ks   = list(k_results.keys())
    cae_accs  = [k_results[k]["cae"]    for k in ks]
    rand_accs = [k_results[k]["random"] for k in ks]
    ax4.plot(ks, cae_accs,  "o-", color="#98C379", lw=2, label="CAE selected", ms=6)
    ax4.plot(ks, rand_accs, "s--", color="#E06C75", lw=2, label="Random",       ms=6)
    ax4.set_xlabel("K (genes selected)"); ax4.set_ylabel("Accuracy")
    ax4.set_title("Accuracy vs K")
    ax4.legend(fontsize=9); ax4.grid(alpha=0.3)

    # Plot 5: Selector logit sharpness 
    # How "one-hot" are the selector rows after training?
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_title("Note: Logit sharpness plot\nrequires model object.\nSee console for values.")
    ax5.text(0.5, 0.5, "Run script fully to see\nall plots.", ha="center",
             va="center", transform=ax5.transAxes, color="gray")

    # Plot 6: Confusion-style class accuracy 
    ax6 = fig.add_subplot(gs[1, 2])
    from sklearn.metrics import confusion_matrix
    import numpy as np
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax6.imshow(cm_norm, cmap="YlGn", vmin=0, vmax=1)
    ax6.set_xticks(range(len(le.classes_)))
    ax6.set_yticks(range(len(le.classes_)))
    ax6.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=8)
    ax6.set_yticklabels(le.classes_, fontsize=8)
    ax6.set_title("Confusion Matrix\n(CAE-selected genes)")
    ax6.set_xlabel("Predicted"); ax6.set_ylabel("True")
    plt.colorbar(im, ax=ax6, fraction=0.046)
    for i in range(len(le.classes_)):
        for j in range(len(le.classes_)):
            ax6.text(j, i, f"{cm_norm[i,j]:.2f}",
                     ha="center", va="center", fontsize=7,
                     color="white" if cm_norm[i,j] > 0.6 else "black")

    out_path = os.path.join(OUTPUT_DIR, "cae_bio_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")
    plt.show()

# MAIN

if __name__ == "__main__":

    # Phase 1: Train main model (K=100) 
    model, train_losses, val_losses, temps = train_cae(k=K, epochs=NUM_EPOCHS)

    # Phase 2: Evaluate 
    acc_cae, acc_rand, acc_all, sel_idx, sel_genes, y_pred = evaluate(model, K)

    # Phase 3: Tune K
    print("\n\n══ HYPERPARAMETER TUNING: varying K ══")
    k_results = tune_k(k_values=(20, 50, 100))

    # Phase 4: Save selected genes 
    gene_df = pd.DataFrame({"rank": range(1, len(sel_genes)+1),
                             "gene": sel_genes,
                             "index_in_dataset": sel_idx})
    gene_out = os.path.join(OUTPUT_DIR, "selected_genes.csv")
    gene_df.to_csv(gene_out, index=False)
    print(f"\nSelected genes saved → {gene_out}")

    # Phase 5: Plots
    plot_training(train_losses, val_losses, temps,
                  acc_cae, acc_rand, acc_all, k_results, sel_genes, y_pred)

    # ── Final summary 

    print(f"  Dataset     : TCGA-PANCAN  {X_df.shape[0]} samples × {X_df.shape[1]} genes")
    print(f"  K selected  : {K} genes  ({K/INPUT_DIM*100:.2f}% of full gene set)")
    print(f"  CAE acc     : {acc_cae:.4f}")
    print(f"  Random acc  : {acc_rand:.4f}  (baseline)")
    print(f"  All-gene acc: {acc_all:.4f}  (upper bound)")
    print(f"  Improvement : +{(acc_cae - acc_rand):.4f} over random baseline")
    print("═"*55)
    print("  → This model performs TRUE FEATURE SELECTION.")
    print("  → At inference, selector uses argmax (one-hot), not softmax.")
    print("  → Genes outside the selected set contribute EXACTLY 0.")
    print("  → Selection is architecturally enforced, not post-hoc.")
