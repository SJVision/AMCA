# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import os
import numpy as np
import torch
from maskrcnn_benchmark.modeling import registry
from torch import nn
from torch.nn import functional as F

from maskrcnn_benchmark.layers import smooth_l1_loss, kl_div_loss, entropy_loss, Label_Smoothing_Regression
from maskrcnn_benchmark.modeling.utils import cat
from .model_msg_passing import IMPContext
from .model_vtranse import VTransEFeature
from .model_vctree import VCTreeLSTMContext
from .model_motifs import LSTMContext, FrequencyBias
from .model_motifs_with_attribute import AttributeLSTMContext
from .model_transformer import TransformerContext
from SHA_GCL_extra.kl_divergence import KL_divergence
from .model_Hybrid_Attention import SHA_Context
from .model_Cross_Attention import CA_Context
from .model_prototype_attention import PBank, MultiHeadAttention, load_prototype_counts
from .utils_relation import layer_init
from maskrcnn_benchmark.data import get_dataset_statistics

from SHA_GCL_extra.utils_funcion import FrequencyBias_GCL
from SHA_GCL_extra.extra_function_utils import generate_num_stage_vector, generate_sample_rate_vector, \
    generate_current_sequence_for_bias, get_current_predicate_idx
from SHA_GCL_extra.group_chosen_function import get_group_splits
import random
import logging

from mamba_ssm import Mamba


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


@registry.ROI_RELATION_PREDICTOR.register("MotifsLikePredictor")
class MotifsLikePredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(MotifsLikePredictor, self).__init__()
        self.config = config
        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.VG_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.VG_NUM_CLASSES
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.GQA_200_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.GQA_200_NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        self.use_bias = config.GLOBAL_SETTING.USE_BIAS

        # load class dict
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes = statistics['obj_classes'], statistics['rel_classes']
        assert self.num_obj_cls == len(obj_classes)
        assert self.num_rel_cls == len(rel_classes)
        # init contextual lstm encoding
        if config.GLOBAL_SETTING.BASIC_ENCODER == 'Motifs':
            self.context_layer = LSTMContext(config, obj_classes, rel_classes, in_channels)
        elif config.GLOBAL_SETTING.BASIC_ENCODER == 'VTransE':
            self.context_layer = VTransEFeature(config, obj_classes, rel_classes, in_channels)
        else:
            exit('wrong mode!')

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)
        self.rel_compress = nn.Linear(self.pooling_dim, self.num_rel_cls, bias=True)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)
        layer_init(self.rel_compress, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        if self.use_bias:
            # convey statistics into FrequencyBias to avoid loading again
            self.freq_bias = FrequencyBias(config, statistics)
        self.criterion_loss = nn.CrossEntropyLoss()

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """

        # encode context infomation
        obj_dists, obj_preds, edge_ctx, _ = self.context_layer(roi_features, proposals, logger)

        # post decode
        edge_rep = self.post_emb(edge_ctx)
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append( torch.cat((head_rep[pair_idx[:,0]], tail_rep[pair_idx[:,1]]), dim=-1) )
            pair_preds.append( torch.stack((obj_pred[pair_idx[:,0]], obj_pred[pair_idx[:,1]]), dim=1) )
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep = self.post_cat(prod_rep)

        if self.use_vision:
            if self.union_single_not_match:
                prod_rep = prod_rep * self.up_dim(union_features)
            else:
                prod_rep = prod_rep * union_features

        rel_dists = self.rel_compress(prod_rep)

        if self.use_bias:
            rel_dists = rel_dists + self.freq_bias.index_with_labels(pair_pred.long())

        add_losses = {}

        if self.training:
            if not self.config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                fg_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
                loss_refine_obj = self.criterion_loss(obj_dists, fg_labels.long())
                add_losses['obj_loss'] = loss_refine_obj
            rel_labels = cat(rel_labels, dim=0)
            add_losses['rel_loss'] = self.criterion_loss(rel_dists, rel_labels)
            return None, None, add_losses
        else:
            obj_dists = obj_dists.split(num_objs, dim=0)
            rel_dists = rel_dists.split(num_rels, dim=0)
            return obj_dists, rel_dists, add_losses


@registry.ROI_RELATION_PREDICTOR.register("VCTreePredictor")
class VCTreePredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(VCTreePredictor, self).__init__()
        self.config = config
        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.VG_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.VG_NUM_CLASSES
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.GQA_200_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.GQA_200_NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels

        # load class dict
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes = statistics['obj_classes'], statistics['rel_classes']
        assert self.num_obj_cls == len(obj_classes)
        assert self.num_rel_cls == len(rel_classes)
        # init contextual lstm encoding
        self.context_layer = VCTreeLSTMContext(config, obj_classes, rel_classes, statistics, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)

        # learned-mixin
        #self.uni_gate = nn.Linear(self.pooling_dim, self.num_rel_cls)
        #self.frq_gate = nn.Linear(self.pooling_dim, self.num_rel_cls)
        self.ctx_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        #self.uni_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        #layer_init(self.uni_gate, xavier=True)
        #layer_init(self.frq_gate, xavier=True)
        layer_init(self.ctx_compress, xavier=True)
        #layer_init(self.uni_compress, xavier=True)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        self.freq_bias = FrequencyBias(config, statistics)
        self.criterion_loss = nn.CrossEntropyLoss()

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """

        # encode context infomation
        obj_dists, obj_preds, edge_ctx, binary_preds = self.context_layer(roi_features, proposals, rel_pair_idxs, logger)

        # post decode
        edge_rep = F.relu(self.post_emb(edge_ctx))
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append( torch.cat((head_rep[pair_idx[:,0]], tail_rep[pair_idx[:,1]]), dim=-1) )
            pair_preds.append( torch.stack((obj_pred[pair_idx[:,0]], obj_pred[pair_idx[:,1]]), dim=1) )
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep = self.post_cat(prod_rep)

        # learned-mixin Gate
        #uni_gate = torch.tanh(self.uni_gate(self.drop(prod_rep)))
        #frq_gate = torch.tanh(self.frq_gate(self.drop(prod_rep)))

        if self.union_single_not_match:
            union_features = self.up_dim(union_features)

        ctx_dists = self.ctx_compress(prod_rep * union_features)
        #uni_dists = self.uni_compress(self.drop(union_features))
        frq_dists = self.freq_bias.index_with_labels(pair_pred.long())

        rel_dists = ctx_dists + frq_dists
        #rel_dists = ctx_dists + uni_gate * uni_dists + frq_gate * frq_dists

        add_losses = {}

        if self.training:
            binary_loss = []
            for bi_gt, bi_pred in zip(rel_binarys, binary_preds):
                bi_gt = (bi_gt > 0).float()
                binary_loss.append(F.binary_cross_entropy_with_logits(bi_pred, bi_gt))
            add_losses["binary_loss"] = sum(binary_loss) / len(binary_loss)
            if not self.config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                fg_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
                loss_refine_obj = self.criterion_loss(obj_dists, fg_labels.long())
                add_losses['obj_loss'] = loss_refine_obj
            rel_labels = cat(rel_labels, dim=0)
            add_losses['rel_loss'] = self.criterion_loss(rel_dists, rel_labels)
            return None, None, add_losses
        else:
            obj_dists = obj_dists.split(num_objs, dim=0)
            rel_dists = rel_dists.split(num_rels, dim=0)
            return obj_dists, rel_dists, add_losses


@registry.ROI_RELATION_PREDICTOR.register("MotifsLike_GCL")
class MotifsLike_GCL(nn.Module):
    def __init__(self, config, in_channels):
        super(MotifsLike_GCL, self).__init__()
        self.config = config
        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.VG_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.VG_NUM_CLASSES
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.GQA_200_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.GQA_200_NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        self.use_bias = config.GLOBAL_SETTING.USE_BIAS

        # load class dict
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes = statistics['obj_classes'], statistics['rel_classes']
        assert self.num_obj_cls==len(obj_classes)
        assert self.num_rel_cls==len(rel_classes)
        # init contextual lstm encoding
        if config.GLOBAL_SETTING.BASIC_ENCODER == 'Motifs':
            self.context_layer = LSTMContext(config, obj_classes, rel_classes, in_channels)
        elif config.GLOBAL_SETTING.BASIC_ENCODER == 'VTransE':
            self.context_layer = VTransEFeature(config, obj_classes, rel_classes, in_channels)
        else:
            exit('wrong mode!')

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # get model configs
        self.Knowledge_Transfer_Mode = config.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_TRANSFER_MODE
        self.no_relation_restrain = config.GLOBAL_SETTING.GCL_SETTING.NO_RELATION_RESTRAIN
        self.zero_label_padding_mode = config.GLOBAL_SETTING.GCL_SETTING.ZERO_LABEL_PADDING_MODE
        self.knowledge_loss_coefficient = config.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_LOSS_COEFFICIENT
        # generate the auxiliary lists
        self.group_split_mode = config.GLOBAL_SETTING.GCL_SETTING.GROUP_SPLIT_MODE
        num_of_group_element_list, predicate_stage_count, self.predicate_incremental_count= get_group_splits(config.GLOBAL_SETTING.DATASET_CHOICE, self.group_split_mode)
        self.max_group_element_number_list = generate_num_stage_vector(num_of_group_element_list)
        self.incre_idx_list, self.max_elemnt_list, self.group_matrix, self.kd_matrix = get_current_predicate_idx(
            num_of_group_element_list, 0.1, config.GLOBAL_SETTING.DATASET_CHOICE)
        self.sample_rate_matrix = generate_sample_rate_vector(config.GLOBAL_SETTING.DATASET_CHOICE, self.max_group_element_number_list)
        self.bias_for_group_split = generate_current_sequence_for_bias(num_of_group_element_list, config.GLOBAL_SETTING.DATASET_CHOICE)

        self.num_groups = len(self.max_elemnt_list)
        self.rel_classifer_all = self.generate_muti_networks(self.num_groups)
        clip_text_prototypes = self._load_clip_text_prototypes('./clip_predicate_embeddings.pt')
        self.register_buffer('clip_text_prototypes', clip_text_prototypes)
        clip_text_dim = clip_text_prototypes.shape[1]
        self.clip_feature_proj_all = nn.ModuleList([
            nn.Linear(self.mlp_dim, clip_text_dim)
            for _ in range(self.num_groups)
        ])
        for clip_feature_proj in self.clip_feature_proj_all:
            layer_init(clip_feature_proj, xavier=True)
        self.clip_logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.CE_loss = nn.CrossEntropyLoss()
        self.simi_CE_loss = nn.CrossEntropyLoss()
        if self.use_bias:
            self.freq_bias_all = self.generate_multi_bias(config, statistics, self.num_groups)
        if self.Knowledge_Transfer_Mode != 'None':
            self.NLL_Loss = nn.NLLLoss()
            self.pre_group_matrix = torch.tensor(self.group_matrix, dtype=torch.int64).cuda()
            self.pre_kd_matrix = torch.tensor(self.kd_matrix, dtype=torch.float16).cuda()
        self.criterion_loss = nn.CrossEntropyLoss()

        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.logit_wt_1 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[0] + 1)).cuda()
            self.logit_wt_2 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[1] + 1)).cuda()
            self.logit_wt_3 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[2] + 1)).cuda()
            self.logit_wt_4 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[3] + 1)).cuda()
            self.logit_wt_5 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[4] + 1)).cuda() 
            self.logit_wt_all = [self.logit_wt_1, self.logit_wt_2, self.logit_wt_3, self.logit_wt_4, self.logit_wt_5]
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.logit_wt_1 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[0] + 1)).cuda()
            self.logit_wt_2 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[1] + 1)).cuda()
            self.logit_wt_3 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[2] + 1)).cuda()
            self.logit_wt_4 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[3] + 1)).cuda()
            self.logit_wt_all = [self.logit_wt_1, self.logit_wt_2, self.logit_wt_3, self.logit_wt_4]
        self.sigmoid = nn.Sigmoid()
        self.logit_wt = nn.Parameter(torch.zeros(1, 51)).cuda()

        self.pred_diversity_list = load_prototype_counts()
        self.num_sub_proto = int(sum(self.pred_diversity_list))
        self.sub_proto_list = range(self.num_sub_proto)
        self.proto_dim = 300
        self.proto_bank = PBank(feat_dim=self.proto_dim, num_proto=self.num_sub_proto)

        self.predicate_proto = []
        pred_proto_tuple = self.proto_bank().split(self.pred_diversity_list)
        for pred_proto in pred_proto_tuple:
            self.predicate_proto.append(pred_proto.mean(dim=0).view(1, -1))
        self.predicate_proto = cat(self.predicate_proto, dim=0).cuda()

        self.negative_mask_sub = torch.ones((self.num_sub_proto, self.num_sub_proto), requires_grad=False).cuda()
        for i in range(self.num_sub_proto):
            self.negative_mask_sub[i, i] = 0

        self.negative_mask = torch.ones((self.num_rel_cls, self.num_rel_cls), requires_grad=False).cuda()
        for i in range(self.num_rel_cls):
            self.negative_mask[i, i] = 0

        self.mlp_dim = 4096
        self.embed_dim = 300
        self.W_pred = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.down_samp = MLP(self.pooling_dim, self.mlp_dim, self.mlp_dim, 2)
        self.project_head = MLP(self.mlp_dim, self.mlp_dim, self.mlp_dim, 2)

        dropout_p = 0.2
        self.dropout_rel = nn.Dropout(dropout_p)
        self.dropout_pred = nn.Dropout(dropout_p)

        self.norm_rel_rep = nn.LayerNorm(self.mlp_dim)
        self.dropout_rel_rep = nn.Dropout(dropout_p)
        self.linear_rel_rep = nn.Linear(self.mlp_dim, self.mlp_dim)

        self.softmax_mask = nn.Parameter(torch.ones([]) * np.log(100000000000), requires_grad=False)
        self.max_temp = 1
        self.curr_temp = self.max_temp
        self.min_temp = 0.1
        self.temp_decay = 0.9998

        self.attn_all = nn.ModuleList([
            MultiHeadAttention(n_head=8, d_model=self.mlp_dim, d_k=int(self.mlp_dim/8), d_v=int(self.mlp_dim/8))
            for _ in range(self.num_groups)
        ])

        self.mamba_all = nn.ModuleList([
                Mamba(d_model=self.mlp_dim, d_state=16, d_conv=4, expand=1)
                for _ in range(self.num_groups)
            ])

        self.mask_general_sub_matching = torch.ones((self.num_sub_proto, self.num_rel_cls), requires_grad=False).cuda()

        self.visual_classifier = nn.Linear(self.mlp_dim, self.num_rel_cls)
        self.predicate_text_embeddings = self.clip_text_prototypes

        text_embed_dim = self.predicate_text_embeddings.shape[1]
        self.rel_rep_align_proj = nn.Linear(self.mlp_dim, text_embed_dim)
        self.align_logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.semantic_gate = nn.Parameter(torch.zeros(1))

        self._build_relation_to_prototype_mapping()

    def _load_clip_text_prototypes(self, embedding_path):
        return torch.load(embedding_path, map_location='cpu').float()

    def compute_clip_alignment_logits(self, relation_features, stage_index, class_count=None):
        projected_features = self.clip_feature_proj_all[stage_index](relation_features)
        projected_features = F.normalize(projected_features, p=2, dim=1, eps=1e-12)

        if class_count is None:
            text_prototypes = self.clip_text_prototypes
        else:
            text_prototypes = self.clip_text_prototypes[:class_count]
        text_prototypes = F.normalize(text_prototypes, p=2, dim=1, eps=1e-12)

        return (
            projected_features
            @ text_prototypes.transpose(0, 1)
            * self.clip_logit_scale.exp()
        )

    def _build_relation_to_prototype_mapping(self):
        self.rel_to_proto_map = {}
        start_idx = 0
        for rel_idx, num_protos in enumerate(self.pred_diversity_list):
            end_idx = start_idx + num_protos
            self.rel_to_proto_map[rel_idx] = list(range(start_idx, end_idx))
            start_idx = end_idx

        print(
            f"Relation-to-prototype mapping built: "
            f"{self.num_rel_cls} classes -> {self.num_sub_proto} sub-prototypes"
        )

    def get_group_prototype_indices(self, group_labels):
        proto_indices = []
        unique_labels = torch.unique(group_labels)

        for label in unique_labels:
            if label.item() == 0:
                continue
            if label.item() in self.rel_to_proto_map:
                proto_indices.extend(self.rel_to_proto_map[label.item()])

        proto_indices = sorted(list(set(proto_indices)))
        return proto_indices
    def group_wise_prototype_enhance(self, group_input, group_labels, predicate_proto_sub, group_idx, use_all_protos=False):
        if use_all_protos:

            proto_indices = list(range(self.num_sub_proto))
        else:

            proto_indices = self.get_group_prototype_indices(group_labels)

        if len(proto_indices) == 0:

            return group_input

        group_proto_sub = predicate_proto_sub[proto_indices]  # [N_proto_group, 4096]

        kv_source = torch.cat([group_input, group_proto_sub], dim=0)  # [N_group+N_proto_group, 4096]
        kv_input = kv_source.unsqueeze(0)  # [1, N_group+N_proto_group, 4096]
        attn_mem_rep, _ = self.attn_all[group_idx](group_input.unsqueeze(0), kv_input, kv_input)
        fusion_mem_rep = F.normalize(attn_mem_rep.squeeze(0), dim=-1)  # [N_group, 4096]

        mamba_input = fusion_mem_rep.unsqueeze(0)  # [1, N_group, 4096]
        mamba_output = self.mamba_all[group_idx](mamba_input).squeeze(0)  # [N_group, 4096]
        mamba_output = F.normalize(mamba_output, p=2, dim=-1)
        group_enhanced = group_input + 0.3 * mamba_output
        return group_enhanced

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        # encode context infomation
        obj_dists, obj_preds, edge_ctx, _ = self.context_layer(roi_features, proposals, logger)

        # post decode
        edge_rep = self.post_emb(edge_ctx)
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append(torch.cat((head_rep[pair_idx[:, 0]], tail_rep[pair_idx[:, 1]]), dim=-1))
            pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep_ctx = self.post_cat(prod_rep)  # [N_rel, pooling_dim]

        if self.union_single_not_match:
            union_feat_proj = self.up_dim(union_features)
        else:
            union_feat_proj = union_features

        rel_rep_base = prod_rep_ctx * self.down_samp(union_feat_proj)  # [N_rel, 4096]

        predicate_proto = self.W_pred(self.predicate_proto)  # [51, 4096]
        predicate_proto_sub = self.W_pred(self.proto_bank())  # [num_sub_proto, 4096]
        predicate_proto = self.project_head(self.dropout_pred(torch.relu(predicate_proto)))
        predicate_proto_sub = self.project_head(self.dropout_pred(torch.relu(predicate_proto_sub)))

        add_losses = {}
        if self.training:
            if not self.config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                fg_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
                loss_refine_obj = self.criterion_loss(obj_dists, fg_labels.long())
                add_losses['obj_loss'] = loss_refine_obj

            rel_labels = cat(rel_labels, dim=0)

            if rel_labels.numel() > 0:
                max_label = max(rel_labels)
                num_groups = self.incre_idx_list[max_label.item()]
                if num_groups == 0:
                    num_groups = max(self.incre_idx_list)
            else:
                max_label = torch.tensor(0, device=roi_features.device)
                num_groups = 0

            cur_chosen_matrix = []
            for i in range(num_groups):
                cur_chosen_matrix.append([])

            for i in range(len(rel_labels)):
                rel_tar = rel_labels[i].item()
                if rel_tar == 0:
                    if self.zero_label_padding_mode == 'rand_insert':
                        random_idx = random.randint(0, num_groups - 1)
                        cur_chosen_matrix[random_idx].append(i)
                    elif self.zero_label_padding_mode == 'rand_choose' or self.zero_label_padding_mode == 'all_include':
                        if self.zero_label_padding_mode == 'rand_choose':
                            rand_zeros = random.random()
                        else:
                            rand_zeros = 1.0
                        if rand_zeros >= 0.4:
                            for zix in range(len(cur_chosen_matrix)):
                                cur_chosen_matrix[zix].append(i)
                else:
                    rel_idx = self.incre_idx_list[rel_tar]
                    random_num = random.random()
                    for j in range(num_groups):
                        act_idx = num_groups - j
                        threshold_cur = self.sample_rate_matrix[act_idx - 1][rel_tar]
                        if random_num <= threshold_cur or act_idx < rel_idx:
                            for k in range(act_idx):
                                cur_chosen_matrix[k].append(i)
                            break

            for i in range(num_groups):
                jdx = i

                if max_label == 0:
                    group_input_base = rel_rep_base
                    group_label = rel_labels
                    group_pairs = pair_pred
                else:
                    group_input_base = rel_rep_base[cur_chosen_matrix[i]]
                    group_label = rel_labels[cur_chosen_matrix[i]]
                    group_pairs = pair_pred[cur_chosen_matrix[i]]

                group_input_enhanced = self.group_wise_prototype_enhance(
                    group_input_base, 
                    group_label, 
                    predicate_proto_sub, 
                    group_idx=jdx
                )

                rel_classier_now = self.rel_classifer_all[jdx]
                group_output_now = rel_classier_now(group_input_enhanced)

                cos_simi = self.compute_clip_alignment_logits(
                    group_input_enhanced,
                    stage_index=jdx,
                    class_count=self.predicate_incremental_count[jdx] + 1
                )

                if self.use_bias:
                    rel_bias_now = self.freq_bias_all[jdx]
                    group_output_now = group_output_now + rel_bias_now.index_with_labels(group_pairs.long())
                group_output_now = 0.6 * group_output_now + 0.4 * cos_simi

                actual_label_now = self.pre_group_matrix[jdx][group_label]
                add_losses['%d_CE_loss' % (jdx + 1)] = self.CE_loss(group_output_now, actual_label_now)

                add_losses['%d_simi_loss' % (jdx + 1)] = self.simi_CE_loss(cos_simi, actual_label_now) * 1.0

                if self.Knowledge_Transfer_Mode == 'KL_logit_Neighbor':
                    if i > 0:
                        jbef = i - 1

                        if max_label == 0:
                            group_input_base_bef = rel_rep_base
                        else:
                            group_input_base_bef = rel_rep_base[cur_chosen_matrix[i]]

                        group_input_enhanced_bef = self.group_wise_prototype_enhance(
                            group_input_base_bef, 
                            group_label, 
                            predicate_proto_sub, 
                            group_idx=jbef
                        )

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced_bef)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced_bef,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        else:
                            group_output_bef = group_output_bef
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi

                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=False)
                            kd_loss_vecify = kd_loss_matrix * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * kd_loss_matrix
                        add_losses['%d%d_kl_loss' % (jbef + 1, jdx + 1)] = kd_loss_final

                elif self.Knowledge_Transfer_Mode == 'KL_logit_TopDown':
                    layer_total_loss = 0
                    for jbef in range(i):

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        else:
                            group_output_bef = group_output_bef
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi
                        kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=False)
                            kd_loss_vecify = kd_loss_matrix * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * kd_loss_matrix
                        layer_total_loss += kd_loss_final

                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = layer_total_loss

                elif self.Knowledge_Transfer_Mode == 'KL_logit_BiDirection':
                    layer_total_loss = 0
                    for jbef in range(i):
                        if max_label == 0:
                            group_input_base_bef = rel_rep_base
                        else:
                            group_input_base_bef = rel_rep_base[cur_chosen_matrix[i]]

                        group_input_enhanced_bef = self.group_wise_prototype_enhance(
                            group_input_base_bef,
                            group_label,
                            predicate_proto_sub,
                            group_idx=jbef
                        )

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced_bef)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced_bef,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        else:
                            group_output_bef = group_output_bef
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi

                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix_td = KL_divergence(group_output_bef[:, 1:],
                                                              group_output_now[:, 1:max_vector],
                                                              reduce=False)
                            kd_loss_matrix_bu = KL_divergence(group_output_now[:, 1:max_vector],
                                                              group_output_bef[:, 1:],
                                                              reduce=False)
                            kd_loss_vecify = (kd_loss_matrix_td + kd_loss_matrix_bu) * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix_td = KL_divergence(group_output_bef[:, 1:],
                                                              group_output_now[:, 1:max_vector],
                                                              reduce=True)
                            kd_loss_matrix_bu = KL_divergence(group_output_now[:, 1:max_vector],
                                                              group_output_bef[:, 1:],
                                                              reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * (kd_loss_matrix_td + kd_loss_matrix_bu)
                        layer_total_loss += kd_loss_final
                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = layer_total_loss        

            # # Pad missing losses
            for i in range(num_groups, self.num_groups):
                jdx = i
                add_losses['%d_CE_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)
                add_losses['%d_simi_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                if self.Knowledge_Transfer_Mode == 'KL_logit_Neighbor':
                    if i > 0:
                        jbef = i - 1
                        add_losses['%d%d_kl_loss' % (jbef + 1, jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                elif self.Knowledge_Transfer_Mode == 'KL_logit_TopDown':
                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                elif self.Knowledge_Transfer_Mode == 'KL_logit_BiDirection':
                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)
            return None, None, add_losses
        else:

            rel_rep_enhanced = self.group_wise_prototype_enhance(
                rel_rep_base,
                None,
                predicate_proto_sub,
                group_idx=self.num_groups-1,
                use_all_protos=True  
            )

            rel_classier_test = self.rel_classifer_all[-1]
            rel_dists = rel_classier_test(rel_rep_enhanced)

            cos_simi = self.compute_clip_alignment_logits(
                rel_rep_enhanced,
                stage_index=self.num_groups - 1
            )

            if self.use_bias:
                rel_bias_test = self.freq_bias_all[-1]
                rel_dists = rel_dists + rel_bias_test.index_with_labels(pair_pred.long())
            rel_dists = 0.6 * rel_dists + 0.4 * cos_simi

            rel_dists = rel_dists.split(num_rels, dim=0)
            obj_dists = obj_dists.split(num_objs, dim=0)

            return obj_dists, rel_dists, add_losses

    def generate_muti_networks(self, num_cls):
        '''generate all the hier-net in the model'''
        self.mlp_dim = 4096
        self.rel_classifer_1 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[0] + 1)
        self.rel_classifer_2 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[1] + 1)
        self.rel_classifer_3 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[2] + 1)
        self.rel_classifer_4 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[3] + 1)
        layer_init(self.rel_classifer_1, xavier=True)
        layer_init(self.rel_classifer_2, xavier=True)
        layer_init(self.rel_classifer_3, xavier=True)
        layer_init(self.rel_classifer_4, xavier=True)
        if num_cls == 4:
            classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3, self.rel_classifer_4]
        elif num_cls < 4:
            exit('wrong num in compress_all')
        else:
            self.rel_classifer_5 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[4] + 1)
            layer_init(self.rel_classifer_5, xavier=True)
            if num_cls == 5:
                classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                 self.rel_classifer_4, self.rel_classifer_5]
            else:
                self.rel_classifer_6 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[5] + 1)
                layer_init(self.rel_classifer_6, xavier=True)
                if num_cls == 6:
                    classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                     self.rel_classifer_4, self.rel_classifer_5, self.rel_classifer_6]
                else:
                    self.rel_classifer_7 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[6] + 1)
                    layer_init(self.rel_classifer_7, xavier=True)
                    classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                     self.rel_classifer_4, self.rel_classifer_5, self.rel_classifer_6,
                                     self.rel_classifer_7]
                    if num_cls > 7:
                        exit('wrong num in compress_all')
        return classifer_all

    def generate_multi_bias(self, config, statistics, num_cls):
        self.freq_bias_1 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[0])
        self.freq_bias_2 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[1])
        self.freq_bias_3 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[2])
        self.freq_bias_4 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[3])
        if num_cls < 4:
            exit('wrong num in multi_bias')
        elif num_cls == 4:
            freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3, self.freq_bias_4]
        else:
            self.freq_bias_5 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[4])
            if num_cls == 5:
                freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3, self.freq_bias_4,
                                 self.freq_bias_5]
            else:
                self.freq_bias_6 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,
                                                      predicate_all_list=self.bias_for_group_split[5])
                if num_cls == 6:
                    freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3,
                                     self.freq_bias_4, self.freq_bias_5, self.freq_bias_6]
                else:
                    self.freq_bias_7 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,
                                                          predicate_all_list=self.bias_for_group_split[6])
                    freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3,
                                     self.freq_bias_4, self.freq_bias_5, self.freq_bias_6, self.freq_bias_7]
                    if num_cls > 7:
                        exit('wrong num in multi_bias')
        return freq_bias_all


@registry.ROI_RELATION_PREDICTOR.register("VCTree_GCL")
class VCTree_GCL(nn.Module):
    def __init__(self, config, in_channels):
        super(VCTree_GCL, self).__init__()
        self.config = config
        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.VG_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.VG_NUM_CLASSES
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.GQA_200_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.GQA_200_NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_bias = config.GLOBAL_SETTING.USE_BIAS

        # load class dict
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes = statistics['obj_classes'], statistics['rel_classes']
        assert self.num_obj_cls == len(obj_classes)
        assert self.num_rel_cls == len(rel_classes)
        # init contextual lstm encoding
        self.context_layer = VCTreeLSTMContext(config, obj_classes, rel_classes, statistics, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # get model configs
        self.Knowledge_Transfer_Mode = config.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_TRANSFER_MODE
        self.no_relation_restrain = config.GLOBAL_SETTING.GCL_SETTING.NO_RELATION_RESTRAIN
        self.zero_label_padding_mode = config.GLOBAL_SETTING.GCL_SETTING.ZERO_LABEL_PADDING_MODE
        self.knowledge_loss_coefficient = config.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_LOSS_COEFFICIENT
        # generate the auxiliary lists
        self.group_split_mode = config.GLOBAL_SETTING.GCL_SETTING.GROUP_SPLIT_MODE
        num_of_group_element_list, predicate_stage_count, self.predicate_incremental_count = get_group_splits(config.GLOBAL_SETTING.DATASET_CHOICE, self.group_split_mode)
        self.max_group_element_number_list = generate_num_stage_vector(num_of_group_element_list)
        self.incre_idx_list, self.max_elemnt_list, self.group_matrix, self.kd_matrix = get_current_predicate_idx(
            num_of_group_element_list, 0.1, config.GLOBAL_SETTING.DATASET_CHOICE)
        self.sample_rate_matrix = generate_sample_rate_vector(config.GLOBAL_SETTING.DATASET_CHOICE, self.max_group_element_number_list)
        self.bias_for_group_split = generate_current_sequence_for_bias(num_of_group_element_list, config.GLOBAL_SETTING.DATASET_CHOICE)

        self.num_groups = len(self.max_elemnt_list)
        self.rel_classifer_all = self.generate_muti_networks(self.num_groups)
        clip_text_prototypes = self._load_clip_text_prototypes('./clip_predicate_embeddings.pt')
        self.register_buffer('clip_text_prototypes', clip_text_prototypes)
        clip_text_dim = clip_text_prototypes.shape[1]
        self.clip_feature_proj_all = nn.ModuleList([
            nn.Linear(self.mlp_dim, clip_text_dim)
            for _ in range(self.num_groups)
        ])
        for clip_feature_proj in self.clip_feature_proj_all:
            layer_init(clip_feature_proj, xavier=True)
        self.clip_logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.CE_loss = nn.CrossEntropyLoss()
        self.simi_CE_loss = nn.CrossEntropyLoss()
        if self.use_bias:
            self.freq_bias_all = self.generate_multi_bias(config, statistics, self.num_groups)
        if self.Knowledge_Transfer_Mode != 'None':
            self.NLL_Loss = nn.NLLLoss()
            self.pre_group_matrix = torch.tensor(self.group_matrix, dtype=torch.int64).cuda()
            self.pre_kd_matrix = torch.tensor(self.kd_matrix, dtype=torch.float16).cuda()
        self.criterion_loss = nn.CrossEntropyLoss()

        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.logit_wt_1 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[0] + 1)).cuda()
            self.logit_wt_2 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[1] + 1)).cuda()
            self.logit_wt_3 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[2] + 1)).cuda()
            self.logit_wt_4 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[3] + 1)).cuda()
            self.logit_wt_5 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[4] + 1)).cuda()
            self.logit_wt_all = [self.logit_wt_1, self.logit_wt_2, self.logit_wt_3, self.logit_wt_4, self.logit_wt_5]
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.logit_wt_1 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[0] + 1)).cuda()
            self.logit_wt_2 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[1] + 1)).cuda()
            self.logit_wt_3 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[2] + 1)).cuda()
            self.logit_wt_4 = nn.Parameter(torch.rand(1, self.max_group_element_number_list[3] + 1)).cuda()
            self.logit_wt_all = [self.logit_wt_1, self.logit_wt_2, self.logit_wt_3, self.logit_wt_4]
        self.sigmoid = nn.Sigmoid()

        self.pred_diversity_list = load_prototype_counts()
        self.num_sub_proto = int(sum(self.pred_diversity_list))
        self.sub_proto_list = range(self.num_sub_proto)
        self.proto_dim = 300
        self.proto_bank = PBank(feat_dim=self.proto_dim, num_proto=self.num_sub_proto)

        self.predicate_proto = []
        pred_proto_tuple = self.proto_bank().split(self.pred_diversity_list)
        for pred_proto in pred_proto_tuple:
            self.predicate_proto.append(pred_proto.mean(dim=0).view(1, -1))
        self.predicate_proto = cat(self.predicate_proto, dim=0).cuda()

        self.negative_mask_sub = torch.ones((self.num_sub_proto, self.num_sub_proto), requires_grad=False).cuda()
        for i in range(self.num_sub_proto):
            self.negative_mask_sub[i, i] = 0

        self.negative_mask = torch.ones((self.num_rel_cls, self.num_rel_cls), requires_grad=False).cuda()
        for i in range(self.num_rel_cls):
            self.negative_mask[i, i] = 0

        self.mlp_dim = 4096
        self.embed_dim = 300
        self.W_pred = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.down_samp = MLP(self.pooling_dim, self.mlp_dim, self.mlp_dim, 2)
        self.project_head = MLP(self.mlp_dim, self.mlp_dim, self.mlp_dim, 2)

        dropout_p = 0.2
        self.dropout_rel = nn.Dropout(dropout_p)
        self.dropout_pred = nn.Dropout(dropout_p)

        self.norm_rel_rep = nn.LayerNorm(self.mlp_dim)
        self.dropout_rel_rep = nn.Dropout(dropout_p)
        self.linear_rel_rep = nn.Linear(self.mlp_dim, self.mlp_dim)

        self.attn_all = nn.ModuleList([
            MultiHeadAttention(n_head=8, d_model=self.mlp_dim, d_k=int(self.mlp_dim/8), d_v=int(self.mlp_dim/8))
            for _ in range(self.num_groups)
        ])

        self.mamba_all = nn.ModuleList([
                Mamba(d_model=self.mlp_dim, d_state=16, d_conv=4, expand=1)
                for _ in range(self.num_groups)
            ])

        self._build_relation_to_prototype_mapping()

    def _load_clip_text_prototypes(self, embedding_path):
        return torch.load(embedding_path, map_location='cpu').float()

    def compute_clip_alignment_logits(self, relation_features, stage_index, class_count=None):
        projected_features = self.clip_feature_proj_all[stage_index](relation_features)
        projected_features = F.normalize(projected_features, p=2, dim=1, eps=1e-12)

        if class_count is None:
            text_prototypes = self.clip_text_prototypes
        else:
            text_prototypes = self.clip_text_prototypes[:class_count]
        text_prototypes = F.normalize(text_prototypes, p=2, dim=1, eps=1e-12)

        return (
            projected_features
            @ text_prototypes.transpose(0, 1)
            * self.clip_logit_scale.exp()
        )

    def _build_relation_to_prototype_mapping(self):
        self.rel_to_proto_map = {}
        start_idx = 0
        for rel_idx, num_protos in enumerate(self.pred_diversity_list):
            end_idx = start_idx + num_protos
            self.rel_to_proto_map[rel_idx] = list(range(start_idx, end_idx))
            start_idx = end_idx

        print(
            f"VCTree relation-to-prototype mapping built: "
            f"{self.num_rel_cls} classes -> {self.num_sub_proto} sub-prototypes"
        )

    def get_group_prototype_indices(self, group_labels):
        proto_indices = []
        unique_labels = torch.unique(group_labels)

        for label in unique_labels:
            if label.item() == 0:
                continue
            if label.item() in self.rel_to_proto_map:
                proto_indices.extend(self.rel_to_proto_map[label.item()])

        proto_indices = sorted(list(set(proto_indices)))
        return proto_indices

    def group_wise_prototype_enhance(self, group_input, group_labels, predicate_proto_sub, group_idx, use_all_protos=False):
        if use_all_protos:
            proto_indices = list(range(self.num_sub_proto))
        else:
            proto_indices = self.get_group_prototype_indices(group_labels)

        if len(proto_indices) == 0:
            return group_input

        group_proto_sub = predicate_proto_sub[proto_indices]  # [N_proto_group, 4096]

        kv_source = torch.cat([group_input, group_proto_sub], dim=0)  # [N_group+N_proto_group, 4096]
        kv_input = kv_source.unsqueeze(0)  # [1, N_group+N_proto_group, 4096]
        attn_mem_rep, _ = self.attn_all[group_idx](group_input.unsqueeze(0), kv_input, kv_input)
        fusion_mem_rep = F.normalize(attn_mem_rep.squeeze(0), dim=-1)  # [N_group, 4096]

        mamba_input = fusion_mem_rep.unsqueeze(0)  # [1, N_group, 4096]
        mamba_output = self.mamba_all[group_idx](mamba_input).squeeze(0)  # [N_group, 4096]
        mamba_output = F.normalize(mamba_output, p=2, dim=-1)
        group_enhanced = group_input + 0.3 * mamba_output
        return group_enhanced

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        # encode context infomation
        obj_dists, obj_preds, edge_ctx, binary_preds = self.context_layer(roi_features, proposals, rel_pair_idxs, logger)

        # post decode
        edge_rep = F.relu(self.post_emb(edge_ctx))
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append(torch.cat((head_rep[pair_idx[:, 0]], tail_rep[pair_idx[:, 1]]), dim=-1))
            pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep_ctx = self.post_cat(prod_rep)  # [N_rel, pooling_dim]

        if self.union_single_not_match:
            union_feat_proj = self.up_dim(union_features)
        else:
            union_feat_proj = union_features

        rel_rep_base = prod_rep_ctx * self.down_samp(union_feat_proj)  # [N_rel, 4096]

        predicate_proto = self.W_pred(self.predicate_proto)  # [51, 4096]
        predicate_proto_sub = self.W_pred(self.proto_bank())  # [num_sub_proto, 4096]
        predicate_proto = self.project_head(self.dropout_pred(torch.relu(predicate_proto)))
        predicate_proto_sub = self.project_head(self.dropout_pred(torch.relu(predicate_proto_sub)))

        add_losses = {}
        if self.training:
            binary_loss = []
            for bi_gt, bi_pred in zip(rel_binarys, binary_preds):
                bi_gt = (bi_gt > 0).float()
                binary_loss.append(F.binary_cross_entropy_with_logits(bi_pred, bi_gt))
            add_losses["binary_loss"] = sum(binary_loss) / len(binary_loss)

            if not self.config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                fg_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
                loss_refine_obj = self.criterion_loss(obj_dists, fg_labels.long())
                add_losses['obj_loss'] = loss_refine_obj

            rel_labels = cat(rel_labels, dim=0)

            if rel_labels.numel() > 0:
                max_label = max(rel_labels)
                num_groups = self.incre_idx_list[max_label.item()]
                if num_groups == 0:
                    num_groups = max(self.incre_idx_list)
            else:
                max_label = torch.tensor(0, device=roi_features.device)
                num_groups = 0

            cur_chosen_matrix = []
            for i in range(num_groups):
                cur_chosen_matrix.append([])

            for i in range(len(rel_labels)):
                rel_tar = rel_labels[i].item()
                if rel_tar == 0:
                    if self.zero_label_padding_mode == 'rand_insert':
                        random_idx = random.randint(0, num_groups - 1)
                        cur_chosen_matrix[random_idx].append(i)
                    elif self.zero_label_padding_mode == 'rand_choose' or self.zero_label_padding_mode == 'all_include':
                        if self.zero_label_padding_mode == 'rand_choose':
                            rand_zeros = random.random()
                        else:
                            rand_zeros = 1.0
                        if rand_zeros >= 0.4:
                            for zix in range(len(cur_chosen_matrix)):
                                cur_chosen_matrix[zix].append(i)
                else:
                    rel_idx = self.incre_idx_list[rel_tar]
                    random_num = random.random()
                    for j in range(num_groups):
                        act_idx = num_groups - j
                        threshold_cur = self.sample_rate_matrix[act_idx - 1][rel_tar]
                        if random_num <= threshold_cur or act_idx < rel_idx:
                            for k in range(act_idx):
                                cur_chosen_matrix[k].append(i)
                            break

            for i in range(num_groups):
                jdx = i

                if max_label == 0:
                    group_input_base = rel_rep_base
                    group_label = rel_labels
                    group_pairs = pair_pred
                else:
                    group_input_base = rel_rep_base[cur_chosen_matrix[i]]
                    group_label = rel_labels[cur_chosen_matrix[i]]
                    group_pairs = pair_pred[cur_chosen_matrix[i]]

                group_input_enhanced = self.group_wise_prototype_enhance(
                    group_input_base, 
                    group_label, 
                    predicate_proto_sub, 
                    group_idx=jdx
                )

                rel_classier_now = self.rel_classifer_all[jdx]
                group_output_now = rel_classier_now(group_input_enhanced)

                cos_simi = self.compute_clip_alignment_logits(
                    group_input_enhanced,
                    stage_index=jdx,
                    class_count=self.predicate_incremental_count[jdx] + 1
                )

                if self.use_bias:
                    rel_bias_now = self.freq_bias_all[jdx]
                    group_output_now = group_output_now + rel_bias_now.index_with_labels(group_pairs.long())
                group_output_now = 0.6 * group_output_now + 0.4 * cos_simi

                actual_label_now = self.pre_group_matrix[jdx][group_label]
                add_losses['%d_CE_loss' % (jdx + 1)] = self.CE_loss(group_output_now, actual_label_now)
                add_losses['%d_simi_loss' % (jdx + 1)] = self.simi_CE_loss(cos_simi, actual_label_now) * 1.0

                if self.Knowledge_Transfer_Mode == 'KL_logit_Neighbor':
                    if i > 0:
                        jbef = i - 1

                        if max_label == 0:
                            group_input_base_bef = rel_rep_base
                        else:
                            group_input_base_bef = rel_rep_base[cur_chosen_matrix[i]]

                        group_input_enhanced_bef = self.group_wise_prototype_enhance(
                            group_input_base_bef, 
                            group_label, 
                            predicate_proto_sub, 
                            group_idx=jbef
                        )

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced_bef)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced_bef,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi

                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=False)
                            kd_loss_vecify = kd_loss_matrix * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * kd_loss_matrix
                        add_losses['%d%d_kl_loss' % (jbef + 1, jdx + 1)] = kd_loss_final

                elif self.Knowledge_Transfer_Mode == 'KL_logit_TopDown':
                    layer_total_loss = 0
                    for jbef in range(i):

                        if max_label == 0:
                            group_input_base_bef = rel_rep_base
                        else:
                            group_input_base_bef = rel_rep_base[cur_chosen_matrix[i]]

                        group_input_enhanced_bef = self.group_wise_prototype_enhance(
                            group_input_base_bef, 
                            group_label, 
                            predicate_proto_sub, 
                            group_idx=jbef
                        )

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced_bef)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced_bef,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi

                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=False)
                            kd_loss_vecify = kd_loss_matrix * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix = KL_divergence(group_output_bef[:, 1:], group_output_now[:, 1:max_vector],
                                                           reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * kd_loss_matrix
                        layer_total_loss += kd_loss_final

                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = layer_total_loss

                elif self.Knowledge_Transfer_Mode == 'KL_logit_BiDirection':
                    layer_total_loss = 0
                    for jbef in range(i):

                        if max_label == 0:
                            group_input_base_bef = rel_rep_base
                        else:
                            group_input_base_bef = rel_rep_base[cur_chosen_matrix[i]]

                        group_input_enhanced_bef = self.group_wise_prototype_enhance(
                            group_input_base_bef, 
                            group_label, 
                            predicate_proto_sub, 
                            group_idx=jbef
                        )

                        rel_classier_bef = self.rel_classifer_all[jbef]
                        group_output_bef = rel_classier_bef(group_input_enhanced_bef)

                        cos_simi = self.compute_clip_alignment_logits(
                            group_input_enhanced_bef,
                            stage_index=jbef,
                            class_count=self.predicate_incremental_count[jbef] + 1
                        )

                        if self.use_bias:
                            rel_bias_bef = self.freq_bias_all[jbef]
                            group_output_bef = group_output_bef + rel_bias_bef.index_with_labels(group_pairs.long())
                        group_output_bef = 0.6 * group_output_bef + 0.4 * cos_simi

                        max_vector = self.max_elemnt_list[jbef] + 1

                        if self.no_relation_restrain:
                            kd_choice_vector = self.pre_kd_matrix[jbef][group_label]
                            kd_loss_matrix_td = KL_divergence(group_output_bef[:, 1:],
                                                              group_output_now[:, 1:max_vector],
                                                              reduce=False)
                            kd_loss_matrix_bu = KL_divergence(group_output_now[:, 1:max_vector],
                                                              group_output_bef[:, 1:],
                                                              reduce=False)
                            kd_loss_vecify = (kd_loss_matrix_td + kd_loss_matrix_bu) * kd_choice_vector
                            kd_loss_final = self.knowledge_loss_coefficient * torch.mean(kd_loss_vecify)
                        else:
                            kd_loss_matrix_td = KL_divergence(group_output_bef[:, 1:],
                                                              group_output_now[:, 1:max_vector],
                                                              reduce=True)
                            kd_loss_matrix_bu = KL_divergence(group_output_now[:, 1:max_vector],
                                                              group_output_bef[:, 1:],
                                                              reduce=True)
                            kd_loss_final = self.knowledge_loss_coefficient * (kd_loss_matrix_td + kd_loss_matrix_bu)
                        layer_total_loss += kd_loss_final

                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = layer_total_loss

            # Pad missing losses to ensure consistent keys for DDP
            for i in range(num_groups, self.num_groups):
                jdx = i
                add_losses['%d_CE_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)
                add_losses['%d_simi_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                if self.Knowledge_Transfer_Mode == 'KL_logit_Neighbor':
                    if i > 0:
                        jbef = i - 1
                        add_losses['%d%d_kl_loss' % (jbef + 1, jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                elif self.Knowledge_Transfer_Mode == 'KL_logit_TopDown':
                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

                elif self.Knowledge_Transfer_Mode == 'KL_logit_BiDirection':
                    if i > 0:
                        add_losses['%d_DKS_loss' % (jdx + 1)] = torch.tensor(0.0, device=roi_features.device)

            return None, None, add_losses
        else:

            rel_rep_enhanced = self.group_wise_prototype_enhance(
                rel_rep_base,
                None,
                predicate_proto_sub,
                group_idx=self.num_groups-1,
                use_all_protos=True
            )

            rel_classier_test = self.rel_classifer_all[-1]
            rel_dists = rel_classier_test(rel_rep_enhanced)

            cos_simi = self.compute_clip_alignment_logits(
                rel_rep_enhanced,
                stage_index=self.num_groups - 1
            )

            if self.use_bias:
                rel_bias_test = self.freq_bias_all[-1]
                rel_dists = rel_dists + rel_bias_test.index_with_labels(pair_pred.long())
            rel_dists = 0.6 * rel_dists + 0.4 * cos_simi

            rel_dists = rel_dists.split(num_rels, dim=0)
            obj_dists = obj_dists.split(num_objs, dim=0)

            return obj_dists, rel_dists, add_losses

    def generate_muti_networks(self, num_cls):
        '''generate all the hier-net in the model'''
        self.mlp_dim = 4096
        self.rel_classifer_1 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[0] + 1)
        self.rel_classifer_2 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[1] + 1)
        self.rel_classifer_3 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[2] + 1)
        self.rel_classifer_4 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[3] + 1)
        layer_init(self.rel_classifer_1, xavier=True)
        layer_init(self.rel_classifer_2, xavier=True)
        layer_init(self.rel_classifer_3, xavier=True)
        layer_init(self.rel_classifer_4, xavier=True)
        if num_cls == 4:
            classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3, self.rel_classifer_4]
        elif num_cls < 4:
            exit('wrong num in compress_all')
        else:
            self.rel_classifer_5 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[4] + 1)
            layer_init(self.rel_classifer_5, xavier=True)
            if num_cls == 5:
                classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                 self.rel_classifer_4, self.rel_classifer_5]
            else:
                self.rel_classifer_6 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[5] + 1)
                layer_init(self.rel_classifer_6, xavier=True)
                if num_cls == 6:
                    classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                     self.rel_classifer_4, self.rel_classifer_5, self.rel_classifer_6]
                else:
                    self.rel_classifer_7 = nn.Linear(self.mlp_dim, self.max_group_element_number_list[6] + 1)
                    layer_init(self.rel_classifer_7, xavier=True)
                    classifer_all = [self.rel_classifer_1, self.rel_classifer_2, self.rel_classifer_3,
                                     self.rel_classifer_4, self.rel_classifer_5, self.rel_classifer_6,
                                     self.rel_classifer_7]
                    if num_cls > 7:
                        exit('wrong num in compress_all')
        return classifer_all

    def generate_multi_bias(self, config, statistics, num_cls):
        self.freq_bias_1 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, 
                                            predicate_all_list=self.bias_for_group_split[0])
        self.freq_bias_2 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,  
                                            predicate_all_list=self.bias_for_group_split[1])
        self.freq_bias_3 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,
                                            predicate_all_list=self.bias_for_group_split[2])
        self.freq_bias_4 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, 
                                            predicate_all_list=self.bias_for_group_split[3])
        if num_cls < 4:
            exit('wrong num in multi_bias')
        elif num_cls == 4:
            freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3, self.freq_bias_4]
        else:
            self.freq_bias_5 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE, predicate_all_list=self.bias_for_group_split[4])
            if num_cls == 5:
                freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3, self.freq_bias_4,
                                 self.freq_bias_5]
            else:
                self.freq_bias_6 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,
                                                      predicate_all_list=self.bias_for_group_split[5])
                if num_cls == 6:
                    freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3,
                                     self.freq_bias_4, self.freq_bias_5, self.freq_bias_6]
                else:
                    self.freq_bias_7 = FrequencyBias_GCL(config, statistics, config.GLOBAL_SETTING.DATASET_CHOICE,
                                                          predicate_all_list=self.bias_for_group_split[6])
                    freq_bias_all = [self.freq_bias_1, self.freq_bias_2, self.freq_bias_3,
                                     self.freq_bias_4, self.freq_bias_5, self.freq_bias_6, self.freq_bias_7]
                    if num_cls > 7:
                        exit('wrong num in multi_bias')
        return freq_bias_all


@registry.ROI_RELATION_PREDICTOR.register("TransLikePredictor")
class TransLikePredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(TransLikePredictor, self).__init__()
        self.config = config
        if config.GLOBAL_SETTING.DATASET_CHOICE == 'VG':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.VG_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.VG_NUM_CLASSES
        elif config.GLOBAL_SETTING.DATASET_CHOICE == 'GQA_200':
            self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.GQA_200_NUM_CLASSES
            self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.GQA_200_NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        self.use_bias = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS

        # load class dict
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes = statistics['obj_classes'], statistics['rel_classes']
        assert self.num_obj_cls == len(obj_classes)
        assert self.num_rel_cls == len(rel_classes)
        # module construct
        if config.GLOBAL_SETTING.BASIC_ENCODER == 'Self-Attention':
            self.context_layer = TransformerContext(config, obj_classes, rel_classes, in_channels)
        elif config.GLOBAL_SETTING.BASIC_ENCODER == 'Cross-Attention':
            self.context_layer = CA_Context(config, obj_classes, rel_classes, in_channels)
        elif config.GLOBAL_SETTING.BASIC_ENCODER == 'Hybrid-Attention':
            self.context_layer = SHA_Context(config, obj_classes, rel_classes, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)
        self.rel_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        self.ctx_compress = nn.Linear(self.hidden_dim * 2, self.num_rel_cls)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.rel_compress, xavier=True)
        layer_init(self.ctx_compress, xavier=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        if self.use_bias:
            # convey statistics into FrequencyBias to avoid loading again
            self.freq_bias = FrequencyBias(config, statistics)
        self.criterion_loss = nn.CrossEntropyLoss()

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """
        obj_dists, obj_preds, edge_ctx = self.context_layer(roi_features, proposals, logger)

        # post decode
        edge_rep = self.post_emb(edge_ctx)
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        # from object level feature to pairwise relation level feature
        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append(torch.cat((head_rep[pair_idx[:, 0]], tail_rep[pair_idx[:, 1]]), dim=-1))
            pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        ctx_gate = self.post_cat(prod_rep)

        # use union box and mask convolution
        if self.use_vision:
            if self.union_single_not_match:
                visual_rep = ctx_gate * self.up_dim(union_features)
            else:
                visual_rep = ctx_gate * union_features

        rel_dists = self.rel_compress(visual_rep) + self.ctx_compress(prod_rep)

        add_losses = {}

        if self.training:
            if not self.config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                fg_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
                loss_refine_obj = self.criterion_loss(obj_dists, fg_labels.long())
                add_losses['obj_loss'] = loss_refine_obj
            rel_labels = cat(rel_labels, dim=0)
            add_losses['rel_loss'] = self.criterion_loss(rel_dists, rel_labels)
            return None, None, add_losses
        else:
            obj_dists = obj_dists.split(num_objs, dim=0)
            rel_dists = rel_dists.split(num_rels, dim=0)
            return obj_dists, rel_dists, add_losses


def make_roi_relation_predictor(cfg, in_channels):
    import time
    result_str = '---'*20
    result_str += ('\n\nthe dataset we use is [ %s ]' % cfg.GLOBAL_SETTING.DATASET_CHOICE)
    if cfg.GLOBAL_SETTING.USE_BIAS:
        result_str += ('\nwe use [ bias ]!')
    else:
        result_str += ('\nwe do [ not ] use bias!')
    result_str += ('\nthe model we use is [ %s ]' % cfg.GLOBAL_SETTING.RELATION_PREDICTOR)
    if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL == True and cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX == True:
        result_str += ('\ntraining mode is [ predcls ]')
    elif cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL == False and cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX == True:
        result_str += ('\ntraining mode is [ sgcls ]')
    elif cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL == False and cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX == False:
        result_str += ('\ntraining mode is [ sgdet ]')
    else:
        exit('wrong training mode!')
    result_str += ('\nlearning rate is [ %.5f ]' % cfg.SOLVER.BASE_LR)
    result_str += ('\nthe knowledge distillation strategy is [ %s ]' % cfg.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_TRANSFER_MODE)
    assert cfg.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_TRANSFER_MODE in ['None', 'KL_logit_Neighbor', 'KL_logit_None',
                                               'KL_logit_TopDown', 'KL_logit_BottomUp', 'KL_logit_BiDirection']
    if cfg.GLOBAL_SETTING.RELATION_PREDICTOR in ['TransLike_GCL', 'TransLikePredictor']:
        result_str += ('\nrel labels=0 is use [ %s ] to process' % cfg.GLOBAL_SETTING.GCL_SETTING.ZERO_LABEL_PADDING_MODE)
        assert cfg.GLOBAL_SETTING.GCL_SETTING.ZERO_LABEL_PADDING_MODE in ['rand_insert', 'rand_choose', 'all_include']
        assert cfg.GLOBAL_SETTING.BASIC_ENCODER in ['Self-Attention', 'Cross-Attention', 'Hybrid-Attention']
        result_str += ('\n-----Transformer layer is [ %d ] in obj and [ %d ] in rel' %
                       (cfg.MODEL.ROI_RELATION_HEAD.TRANSFORMER.OBJ_LAYER,
                        cfg.MODEL.ROI_RELATION_HEAD.TRANSFORMER.REL_LAYER))
        result_str += ('\n-----Transformer mode is [ %s ]' % cfg.GLOBAL_SETTING.BASIC_ENCODER)
    if cfg.GLOBAL_SETTING.RELATION_PREDICTOR in ['MotifsLike_GCL', 'MotifsLikePredictor']:
        assert cfg.GLOBAL_SETTING.BASIC_ENCODER in ['Motifs', 'VTransE']
        result_str += ('\n-----Model mode is [ %s ]' % cfg.GLOBAL_SETTING.BASIC_ENCODER)

    num_of_group_element_list, predicate_stage_count, predicate_incremental_count = get_group_splits(cfg.GLOBAL_SETTING.DATASET_CHOICE, cfg.GLOBAL_SETTING.GCL_SETTING.GROUP_SPLIT_MODE)
    max_group_element_number_list = generate_num_stage_vector(num_of_group_element_list)
    incre_idx_list, max_elemnt_list, group_matrix, kd_matrix = get_current_predicate_idx(
        num_of_group_element_list, cfg.GLOBAL_SETTING.GCL_SETTING.NO_RELATION_PENALTY, cfg.GLOBAL_SETTING.DATASET_CHOICE)
    result_str += ('\n   the number of elements in each group is {}'.format(incre_idx_list))
    result_str += ('\n   incremental stage list is {}'.format(num_of_group_element_list))
    result_str += ('\n   the length of each line in group is {}'.format(predicate_stage_count))
    result_str += ('\n   the max number of elements in each group is {}'.format(max_group_element_number_list))
    result_str += ('\n   the knowledge distillation strategy is [ %s ]' % cfg.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_TRANSFER_MODE)
    result_str += ('\n   the penalty for whole distillation loss is [ %.2f ]' % cfg.GLOBAL_SETTING.GCL_SETTING.KNOWLEDGE_LOSS_COEFFICIENT)
    with open(os.path.join(cfg.OUTPUT_DIR, 'control_info.txt'), 'w') as outfile:
        outfile.write(result_str)
    result_str += '\n\n'
    result_str += '---'*20
    print(result_str)
    time.sleep(2)
    func = registry.ROI_RELATION_PREDICTOR[cfg.GLOBAL_SETTING.RELATION_PREDICTOR]
    return func(cfg, in_channels)
