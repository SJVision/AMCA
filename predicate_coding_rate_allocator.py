import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import json
import h5py
import numpy as np
import torch
from collections import Counter, defaultdict
from tqdm import tqdm


class VGDataLoader:
    def __init__(self, vg_data_dir="vg/"):
        self.vg_data_dir = vg_data_dir
        self.ind_to_classes = []
        self.ind_to_predicates = []
        self.canonical_predicates = {}

    def load_dictionaries(self):
        dict_path = os.path.join(self.vg_data_dir, "VG-SGG-dicts.json")
        with open(dict_path, "r", encoding="utf-8") as f:
            vg_dict = json.load(f)

        label_to_idx = vg_dict.get("label_to_idx", {})
        predicate_to_idx = vg_dict.get("predicate_to_idx", {})
        label_to_idx.setdefault("__background__", 0)
        predicate_to_idx.setdefault("__background__", 0)

        self.ind_to_classes = sorted(label_to_idx, key=label_to_idx.get)
        self.ind_to_predicates = sorted(predicate_to_idx, key=predicate_to_idx.get)

        self.canonical_predicates = {
            int(predicate_id): predicate_name
            for predicate_id, predicate_name
            in vg_dict["idx_to_predicate"].items()
            if int(predicate_id) != 0
        }
        expected_ids = list(range(1, len(self.canonical_predicates) + 1))
        if sorted(self.canonical_predicates) != expected_ids:
            raise ValueError("VG predicate IDs must be consecutive and start from 1")

        return self.ind_to_classes, self.ind_to_predicates

    def load_relationships_from_json(self):
        relationships_path = os.path.join(self.vg_data_dir, "relationships.json")
        objects_path = os.path.join(self.vg_data_dir, "objects.json")

        with open(relationships_path, "r", encoding="utf-8") as f:
            relationships_data = json.load(f)
        with open(objects_path, "r", encoding="utf-8") as f:
            objects_data = json.load(f)

        object_names = {}
        for image_objects in objects_data:
            for obj in image_objects.get("objects", []):
                obj_id = obj.get("object_id")
                names = obj.get("names", [])
                if obj_id is not None and names:
                    object_names[obj_id] = names[0]

        predicate_to_idx = {
            predicate: idx
            for idx, predicate in enumerate(self.ind_to_predicates)
        }
        predicate_pairs = defaultdict(list)

        for image_relationships in tqdm(relationships_data):
            for relation in image_relationships.get("relationships", []):
                subject_id = relation.get("subject", {}).get("object_id")
                object_id = relation.get("object", {}).get("object_id")
                predicate = relation.get("predicate")

                if subject_id not in object_names or object_id not in object_names:
                    continue

                predicate_idx = predicate_to_idx.get(predicate)
                if predicate_idx is not None:
                    predicate_pairs[predicate_idx].append(
                        (object_names[subject_id], object_names[object_id])
                    )

        return dict(predicate_pairs)

    def load_relationships_from_h5(self):
        h5_path = os.path.join(self.vg_data_dir, "VG-SGG-with-attri.h5")
        if not os.path.isfile(h5_path):
            return self.load_relationships_from_json()

        predicate_pairs = defaultdict(list)
        with h5py.File(h5_path, "r") as f:
            train_indices = np.where(f["split"][:] == 0)[0]
            labels = f["labels"][:, 0]
            relationships = f["relationships"][:]
            predicates = f["predicates"][:, 0]
            first_box = f["img_to_first_box"][:]
            last_box = f["img_to_last_box"][:]
            first_relation = f["img_to_first_rel"][:]
            last_relation = f["img_to_last_rel"][:]

            for image_idx in tqdm(train_indices):
                if first_relation[image_idx] < 0:
                    continue

                object_start = first_box[image_idx]
                object_end = last_box[image_idx]
                relation_start = first_relation[image_idx]
                relation_end = last_relation[image_idx]
                image_labels = labels[object_start:object_end + 1]
                image_relationships = relationships[relation_start:relation_end + 1]
                image_predicates = predicates[relation_start:relation_end + 1]

                for relation, predicate_idx in zip(
                    image_relationships,
                    image_predicates,
                ):
                    subject_idx = relation[0] - object_start
                    object_idx = relation[1] - object_start
                    if not (
                        0 <= subject_idx < len(image_labels)
                        and 0 <= object_idx < len(image_labels)
                    ):
                        continue

                    subject_class = image_labels[subject_idx]
                    object_class = image_labels[object_idx]
                    if (
                        subject_class < len(self.ind_to_classes)
                        and object_class < len(self.ind_to_classes)
                    ):
                        predicate_pairs[int(predicate_idx)].append(
                            (
                                self.ind_to_classes[subject_class],
                                self.ind_to_classes[object_class],
                            )
                        )

        return dict(predicate_pairs)


class GloVeEmbedding:
    def __init__(self, glove_path="glove/glove.6B.200d.pt"):
        self.glove_path = glove_path
        self.embedding_dim = 200
        self.word_to_idx = {}
        self.embeddings = None
        self.load_glove()

    def load_glove(self):
        if self.glove_path.endswith(".pt"):
            try:
                glove_data = torch.load(self.glove_path, map_location="cpu")
                if isinstance(glove_data, dict):
                    self.word_to_idx = glove_data.get("word_to_idx", {})
                    self.embeddings = glove_data.get("embeddings")
                else:
                    self._load_from_txt()
            except Exception:
                self._load_from_txt()
        else:
            self._load_from_txt()

    def _load_from_txt(self):
        txt_path = self.glove_path.replace(".pt", ".txt")
        if not os.path.isfile(txt_path):
            txt_path = "glove/glove.6B.200d.txt"

        embeddings = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(tqdm(f, desc="Loading GloVe")):
                values = line.strip().split()
                self.word_to_idx[values[0]] = idx
                embeddings.append(np.asarray(values[1:], dtype=np.float32))

        self.embeddings = torch.tensor(np.asarray(embeddings), dtype=torch.float32)
        torch.save(
            {
                "word_to_idx": self.word_to_idx,
                "embeddings": self.embeddings,
            },
            self.glove_path,
        )

    def get_word_embedding(self, word):
        word_idx = self.word_to_idx.get(word.lower().strip())
        if word_idx is None:
            return torch.zeros(self.embedding_dim, dtype=torch.float32)
        return self.embeddings[word_idx].clone()

    def get_phrase_embedding(self, phrase):
        words = phrase.lower().strip().split()
        if not words:
            return torch.zeros(self.embedding_dim, dtype=torch.float32)
        return torch.stack([
            self.get_word_embedding(word)
            for word in words
        ]).mean(dim=0)


class SemanticRadiusKSelector:
    def __init__(self, vg_data_dir="vg/", glove_path="glove/glove.6B.200d.pt"):
        self.glove = GloVeEmbedding(glove_path)
        self.vg_loader = VGDataLoader(vg_data_dir)
        self.ind_to_classes, self.ind_to_predicates = (
            self.vg_loader.load_dictionaries()
        )
        self.canonical_predicates = self.vg_loader.canonical_predicates

        try:
            self.predicate_pairs = self.vg_loader.load_relationships_from_h5()
        except Exception:
            self.predicate_pairs = self.vg_loader.load_relationships_from_json()

    def compute_relation_pair_vectors(self, pred_idx):
        vectors = []
        pair_info = []
        for subject_class, object_class in self.predicate_pairs.get(pred_idx, []):
            subject_embedding = self.glove.get_phrase_embedding(subject_class)
            object_embedding = self.glove.get_phrase_embedding(object_class)
            vectors.append(torch.cat([subject_embedding, object_embedding], dim=0))
            pair_info.append((subject_class, object_class))
        return vectors, pair_info

    def compute_semantic_radius(self, vectors):
        if not vectors:
            return 0.0, None

        vectors_tensor = torch.stack(vectors)
        centroid = vectors_tensor.mean(dim=0)
        radius = torch.norm(
            vectors_tensor - centroid,
            p=2,
            dim=1,
        ).mean().item()
        return radius, centroid


def collect_data(
    vg_data_dir="vg/",
    glove_path="glove/glove.6B.200d.pt",
):
    selector = SemanticRadiusKSelector(
        vg_data_dir=vg_data_dir,
        glove_path=glove_path,
    )
    canonical_predicates = selector.canonical_predicates

    radii            = {}
    instance_vectors = {}
    pred_names       = {}
    pair_counts      = {}

    print("\n[Initialization] Extracting predicate instance feature vectors...")
    num_preds = len(selector.ind_to_predicates)

    for pred_idx in tqdm(range(1, num_preds)):
        if pred_idx not in canonical_predicates:
            continue

        vectors, _ = selector.compute_relation_pair_vectors(pred_idx)
        if len(vectors) < 2:
            continue

        name = canonical_predicates[pred_idx]
        selector_name = selector.ind_to_predicates[pred_idx]
        if selector_name != name:
            raise ValueError(
                f"Predicate ID/name mismatch: ID={pred_idx}, "
                f"selector='{selector_name}', canonical='{name}'"
            )

        pred_names[pred_idx]  = name
        pair_counts[pred_idx] = len(vectors)

        vecs_np = torch.stack(vectors).numpy().astype(np.float32)
        instance_vectors[pred_idx] = vecs_np

        radius, _ = selector.compute_semantic_radius(vectors)
        radii[pred_idx] = float(radius)

    invalid_ids = [pid for pid in pred_names if pid not in canonical_predicates]
    if invalid_ids:
        raise ValueError(f"Invalid predicate IDs found: {invalid_ids}")

    return (
        radii,
        instance_vectors,
        pred_names,
        pair_counts,
        canonical_predicates,
    )

def compute_energy_coding_rate(vecs_np, alpha=1.0):
    if len(vecs_np) < 2:
        return 0.0

    centered = vecs_np.astype(np.float64) - vecs_np.mean(axis=0, keepdims=True)

    covariance = (centered.T @ centered) / len(vecs_np)

    eigenvalues = np.linalg.eigvalsh(covariance)

    eigenvalues = np.maximum(eigenvalues, 0.0)

    rate = 0.5 * np.sum(np.log(1.0 + alpha * eigenvalues))

    return float(rate)

def allocate_k_by_relative_dispersion(energies):
    positive_energies = [e for e in energies.values() if e > 0]
    if not positive_energies:
        return {pid: 1 for pid in energies}

    e_min = min(positive_energies)
    result = {}
    for pid, energy in energies.items():
        if energy <= 0:
            result[pid] = 1
        else:
            result[pid] = max(1, int(math.ceil(energy / e_min)))
    return result

def print_stats(k_map, pred_names, radii):
    vals = list(k_map.values())
    cnts = Counter(vals)
    print(f"\n{'═'*65}")
    print("  Feature Coding Rate Prototype Allocation Statistics")
    print(f"  K range: [{min(vals)}, {max(vals)}]  "
          f"Mean: {np.mean(vals):.2f}  Std: {np.std(vals):.2f}")

    dist = "  K distribution: " + "  ".join(
        f"K={k}:{cnts[k]}" for k in sorted(cnts)
    )
    print(dist)

    top3 = sorted(k_map.items(), key=lambda x: -x[1])[:3]
    bot3 = sorted(k_map.items(), key=lambda x:  x[1])[:3]
    
    print("\n  High-information-capacity predicates (largest K):")
    for p, k in top3:
        print(f"    - {pred_names.get(p,'?'):<12} (K={k}, R={radii.get(p,0):.2f})")
        
    print("\n  Low-information-capacity predicates (smallest K):")
    for p, k in bot3:
        print(f"    - {pred_names.get(p,'?'):<12} (K={k}, R={radii.get(p,0):.2f})")
    print(f"{'═'*65}\n")

def save_results(k_map, energies, pred_names, pair_counts, canonical_predicates,
                 out_path=None):
    if out_path is None:
        out_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "coding_rate_k_results.json",
        )

    output = {
        "description": "Prototype Allocation K(p) via Information-Theoretic Feature Coding Rate (Semantic Volume)",
        "predicate_stats": {}
    }
    
    sorted_pids = sorted(k_map.keys(), key=lambda p: -energies[p])
    
    for pid in sorted_pids:
        if pid not in canonical_predicates:
            raise ValueError(f"Invalid predicate ID while saving results: {pid}")

        canonical_name = canonical_predicates[pid]
        pred_name = pred_names.get(pid, "?")
        if pred_name != canonical_name:
            raise ValueError(
                f"Predicate ID/name mismatch while saving: ID={pid}, "
                f"pred_names='{pred_name}', canonical='{canonical_name}'"
            )

        output["predicate_stats"][str(pid)] = {
            "predicate": canonical_name,
            "k_value": int(k_map[pid]),
            "coding_rate_energy": round(float(energies[pid]), 6),
            "pair_count": int(pair_counts.get(pid, 0))
        }
        
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Allocation results saved to: {out_path}")

def main():
    VG_DATA_DIR = "vg/"
    GLOVE_PATH  = "glove/glove.6B.200d.pt"
    ALPHA_PARAM = 1.0
    (
        radii,
        instance_vectors,
        pred_names,
        pair_counts,
        canonical_predicates,
    ) = collect_data(
        VG_DATA_DIR,
        GLOVE_PATH,
    )

    if not radii:
        print("Error: no valid data found. Check the dataset paths.")
        return

    print("\n[Computing] Calculating predicate feature coding rates "
          "R(p) = 0.5 * log det(I + α * Σ_p)...")
    energies = {
        predicate_id: compute_energy_coding_rate(vectors, alpha=ALPHA_PARAM)
        for predicate_id, vectors in instance_vectors.items()
    }
    
    e_min_pid = min(energies, key=energies.get)
    print(f"  > Minimum coding-rate reference R_min = "
          f"{energies[e_min_pid]:.6f} "
          f"(predicate: '{pred_names.get(e_min_pid)}')")

    print("[Allocation] Mapping coding rates to prototype counts with "
          "K(p) = ceil(R(p) / R_min)...")
    k_map = allocate_k_by_relative_dispersion(energies)

    print_stats(k_map, pred_names, radii)
    save_results(k_map, energies, pred_names, pair_counts, canonical_predicates)

if __name__ == "__main__":
    main()
