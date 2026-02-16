"""
This script provides an exmaple to wrap UER-py for classification.
"""
import os
import sys
import config
import random
import argparse
import torch
torch.cuda.set_per_process_memory_fraction(0.8)
import torch.nn as nn
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts
import tqdm
import numpy as np
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score
#slg
import ast
#slg

class ClassifierAddFeature(nn.Module):        #分类层就两个线性层，中间使用一个tanh激活函数进行连接。
    def __init__(self, args):
        super(ClassifierAddFeature, self).__init__()
        self.num_heads = args.num_heads
        self.embedding = str2embedding[args.embedding](args, len(args.tokenizer.vocab)) #词嵌入层 将原始字节序列转换为向量 字词--> token ID向量
        self.encoder = str2encoder[args.encoder](args)  #编码器层 编码器层由多个Transformer层堆叠而成 生成最终表示向量  token ID向量 --> CLS
        self.labels_num = args.labels_num   #标签数量
        self.pooling = args.pooling     # 池化方式，默认"first"取CLS
        self.soft_targets = args.soft_targets   #软标签参数（知识蒸馏相关）  # 是否使用软标签
        self.soft_alpha = args.soft_alpha       # 软标签权重
        self.output_layer_1 = nn.Linear(args.hidden_size, args.hidden_size) # 输出层参数
        self.output_layer_2 = nn.Linear(args.hidden_size, self.labels_num)  # 输出层参数
        self.stats_proj = nn.Sequential(
            nn.Linear(args.add_feature_num, 256),   # 统计特征多尺度投影  分层投影，增强了低维特征的表达能力
            nn.LayerNorm(256),  # 进行LayerNorm
            nn.GELU(),
            nn.Dropout(0.1),  # 新增Dropout
            nn.Linear(256, args.hidden_size),  # 映射到hidden_size
            
        )
        self.gate_attn = nn.MultiheadAttention(      # 多头注意力门控  多头注意力增强门控
            embed_dim=args.hidden_size*2, 
            num_heads=self.num_heads,
            dropout=0.1
        )
        self.gate_net = nn.Sequential(  # 动态门控网络  同一标量门控
            nn.Linear(args.hidden_size*2, args.hidden_size),
            nn.ReLU(),
            nn.Linear(args.hidden_size, 1),
            nn.Sigmoid()
        )
        self.cross_proj = nn.Linear(args.hidden_size * 3, args.hidden_size)  # 特征交叉层
        self.output = nn.Sequential(    # 分类输出层
            nn.LayerNorm(args.hidden_size),
            nn.Linear(args.hidden_size, self.labels_num)
        )
        #预训练阶段，主要训练两个核心组件：嵌入层和编码器层。  微调阶段， 在预训练的基础上添加分类头。
    def forward(self, src, tgt, seg, soft_tgt=None, stats_feat=None, trace=False):
        """
        Args:
            src: [batch_size x seq_length]
            tgt: [batch_size]
            seg: [batch_size x seq_length]
        """
        # Embedding.
        emb = self.embedding(src, seg)  #torch.Size([batch_size, 320, 768])
        # Encoder.
        output = self.encoder(emb, seg) 
        temp_output = output
        # Target.
        if self.pooling == "mean":
            output = torch.mean(output, dim=1)
        elif self.pooling == "max":
            output = torch.max(output, dim=1)[0]
        elif self.pooling == "last":
            output = output[:, -1, :]
        else:
            output = output[:, 0, :]    
            
        stats_feat = torch.nan_to_num(stats_feat, nan=0.0, posinf=1e4, neginf=-1e4)
        stats_proj = self.stats_proj(stats_feat)  
        flow_vector = torch.cat([output, stats_proj], dim=1) 
        attn_out, _ = self.gate_attn(
            flow_vector.unsqueeze(0),  # [1, 16, 768*2]
            flow_vector.unsqueeze(0),  # [1, 16, 768*2]
            flow_vector.unsqueeze(0)   # [1, 16, 768*2]
        )       #attn_out.shape: [1, 16, 768*2] 
        attn_out = attn_out.squeeze(0)  # [16, 768*2]
        gate = self.gate_net(attn_out)  # [16, 768*2] --> [16, 768]
        cross_term = output * stats_proj 
        fused_feat = gate * output + (1 - gate) * stats_proj + cross_term  

        logits = self.output(fused_feat)
        if tgt is not None:
            if self.soft_targets and soft_tgt is not None:
                loss = self.soft_alpha * nn.MSELoss()(logits, soft_tgt) + (1 - self.soft_alpha) * nn.NLLLoss()(nn.LogSoftmax(dim=-1)(logits), tgt.view(-1))
            else:
                loss = nn.NLLLoss()(nn.LogSoftmax(dim=-1)(logits), tgt.view(-1))       
            return loss, logits     
        else:
            return None, logits

            #return temp_output, logits

def count_labels_num(path):
    labels_set, columns = set(), {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line.strip().split("\t")
            label = int(line[columns["label"]])
            labels_set.add(label)
    return len(labels_set)


def load_or_initialize_parameters(args, model):
    if args.pretrained_model_path is not None:
        print("Initialize with pretrained model.")
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location={'cuda:1':'cuda:0', 'cuda:2':'cuda:0', 'cuda:3':'cuda:0'}), strict=False)
    else:
        print("Initialize with normal distribution.")
        for n, p in list(model.named_parameters()):
            if "gamma" not in n and "beta" not in n:
                p.data.normal_(0, 0.02)


def build_optimizer(args, model):
    param_optimizer = list(model.named_parameters())    
    no_decay = ['bias', 'gamma', 'beta']    
    optimizer_grouped_parameters = [       
                {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.01},
                {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.0}
    ]
    if args.optimizer in ["adamw"]: # 根据指定的优化器类型创建优化器
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate, correct_bias=False)
    else:       # 其他优化器：不使用参数缩放和相对步长
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate,
                                                  scale_parameter=False, relative_step=False)
    if args.scheduler in ["constant"]:     
        scheduler = str2scheduler[args.scheduler](optimizer)   
    elif args.scheduler in ["constant_with_warmup"]:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup)  
    else:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup, args.train_steps)
    return optimizer, scheduler


def batch_loader(batch_size, src, tgt, seg, soft_tgt=None, feature=None):
    instances_num = src.size()[0]
    for i in range(instances_num // batch_size):
        src_batch = src[i * batch_size : (i + 1) * batch_size, :]
        tgt_batch = tgt[i * batch_size : (i + 1) * batch_size]
        seg_batch = seg[i * batch_size : (i + 1) * batch_size, :]
        if feature is not None:
            feature_batch = feature[i * batch_size : (i + 1) * batch_size, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            if feature is not None:
                
                yield src_batch, tgt_batch, seg_batch, soft_tgt_batch, feature_batch
            else:
                yield src_batch, tgt_batch, seg_batch, soft_tgt_batch, None
            # soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            # yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            if feature is not None:
                yield src_batch, tgt_batch, seg_batch, None, feature_batch
            else:
                yield src_batch, tgt_batch, seg_batch, None, None
    if instances_num > instances_num // batch_size * batch_size:
        src_batch = src[instances_num // batch_size * batch_size :, :]
        tgt_batch = tgt[instances_num // batch_size * batch_size :]
        seg_batch = seg[instances_num // batch_size * batch_size :, :]
        if feature is not None:
            feature_batch = feature[instances_num // batch_size * batch_size :, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[instances_num // batch_size * batch_size :, :]
            if feature is not None:
                yield src_batch, tgt_batch, seg_batch, soft_tgt_batch, feature_batch
            else:
                yield src_batch, tgt_batch, seg_batch, soft_tgt_batch, None
        else:
            if feature is not None:
                yield src_batch, tgt_batch, seg_batch, None, feature_batch
            else:
                yield src_batch, tgt_batch, seg_batch, None, None

def parse_features(feature_str):
    feature_list = ast.literal_eval(feature_str)
    float_list = [float(item) for item in feature_list]
    return float_list

def read_dataset(args, path):   #读取数据集并将其转换为模型可处理的格式。
    dataset, columns = [], {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line[:-1].split("\t")
            tgt = int(line[columns["label"]])

            if args.soft_targets and "logits" in columns.keys():
                soft_tgt = [float(value) for value in line[columns["logits"]].split(" ")]
            if "text_b" not in columns:  # Sentence classification.
                text_a = line[columns["text_a"]]
                src = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a))  
                seg = [1] * len(src)
            else:  # Sentence-pair classification. 
                text_a, text_b = line[columns["text_a"]], line[columns["text_b"]]
                src_a = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a) + [SEP_TOKEN])
                src_b = args.tokenizer.convert_tokens_to_ids(args.tokenizer.tokenize(text_b) + [SEP_TOKEN])
                src = src_a + src_b
                seg = [1] * len(src_a) + [2] * len(src_b)

            if len(src) > args.seq_length:      #把超长向量截取成固定长度
                src = src[: args.seq_length]
                seg = seg[: args.seq_length]
            while len(src) < args.seq_length:   #把不够长的向量填充成固定长度
                src.append(0)
                seg.append(0)
            if args.add_feature:   #添加额外特征
                feature = list()
                try:
                    feature = parse_features(line[columns["feature"]])
                except Exception as e:
                    print(f"Error parsing feature: {e}")
                if len(feature) == 0:
                    feature = [-1] * args.add_feature_num
                if args.soft_targets and "logits" in columns.keys():    #软标签：与蒸馏有关
                    dataset.append((src, tgt, seg, soft_tgt, feature))
                else:
                    dataset.append((src, tgt, seg, feature))     #token ID序列、标签、段落标识
            else:
                if args.soft_targets and "logits" in columns.keys():    #软标签：与蒸馏有关
                    dataset.append((src, tgt, seg, soft_tgt))
                else:
                    dataset.append((src, tgt, seg))     #token ID序列、标签、段落标识

    return dataset  #[([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 0, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 1, [...]), ([...], 0, [...]), ([...], 1, [...]), ([...], 1, [...]), ...]

def train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch=None, feature_batch=None):  #训练模型
    model.zero_grad()

    src_batch = src_batch.to(args.device)
    tgt_batch = tgt_batch.to(args.device)       #[batch_size, length]
    seg_batch = seg_batch.to(args.device)   #torch.Size([21, 320])
    if soft_tgt_batch is not None:
        soft_tgt_batch = soft_tgt_batch.to(args.device)
    if feature_batch is not None:
        feature_batch = feature_batch.to(args.device)
    if args.add_feature:
        loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch, feature_batch)
    else:
        loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
    # loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
    if torch.cuda.device_count() > 1:
        loss = torch.mean(loss)

    if args.fp16:
        with args.amp.scale_loss(loss, optimizer) as scaled_loss:
            scaled_loss.backward()
    else:
        loss.backward()

    optimizer.step()    #根据梯度更新参数
    scheduler.step()    #根据调度策略调整学习率

    return loss #损失值
#slg
def get_src_tgt_seg_soft_feature(args, dataset):  #获取特征向量
    src = torch.LongTensor([sample[0] for sample in dataset])
    tgt = torch.LongTensor([sample[1] for sample in dataset])
    seg = torch.LongTensor([sample[2] for sample in dataset])
    if args.soft_targets:                                           #1226MiB
        soft_tgt = torch.FloatTensor([example[3] for example in trainset])
    else:
        soft_tgt = None
    #slg
    if args.add_feature:
        #提取有效特征
        valid_features = [example[-1] for example in dataset if not all(f == -1 for f in example[-1])]

        valid_features_array = np.array(valid_features)  #将特征转换为numpy数组
        if args.feature_min is None:
            min_vals = np.min(valid_features_array, axis=0)
            max_vals = np.max(valid_features_array, axis=0)
            args.feature_min = min_vals
            args.feature_max = max_vals
        else:
            min_vals = args.feature_min
            max_vals = args.feature_max
        max_vals[max_vals == min_vals] = min_vals[max_vals == min_vals] + 1 #避免除零
        # 应用归一化
        normalized_features = []
        for example in dataset:
            feature = example[-1]
            if all(f == -1 for f in feature):
                normalized_features.append(feature)  # 保留全为 -1 的特征项
            else:
                normalized_feature = (np.array(feature) - min_vals) / (max_vals - min_vals)
                normalized_features.append(normalized_feature.tolist())

        # normalized_features_tensors = [torch.FloatTensor(feature) for feature in normalized_features]   # 将特征转换为张量
        normalized_features_tensors = torch.FloatTensor([feature for feature in normalized_features])  #将列表转换为张量
    else:
        normalized_features_tensors = None
    return src, tgt, seg, soft_tgt, normalized_features_tensors  #返回token ID序列、标签、段落标识、特征向量
    #slg
#slg

def evaluate(args, dataset, print_confusion_matrix=False, all_test=0):  #进行模型评估
    src, tgt, seg, _, feature = get_src_tgt_seg_soft_feature(args, dataset)  #获取特征向量    
    #slg

    batch_size = args.batch_size

    correct = 0 # 正确预测的样本数
    # Confusion matrix.
    confusion = torch.zeros(args.labels_num, args.labels_num, dtype=torch.long) # 初始化混淆矩阵，大小为 labels_num x labels_num
    y_true, y_pred = [], [] # 存储真实标签和预测标签
    args.model.eval()    # 将模型设置为评估模式

    for i, (src_batch, tgt_batch, seg_batch, _, feature_batch) in enumerate(batch_loader(batch_size, src, tgt, seg, None, feature)):
        all_test += len(src_batch)
        src_batch = src_batch.to(args.device)
        # print(src_batch[0][113],args.tokenizer.convert_ids_to_tokens([src_batch.cpu().numpy()[0][113]]))
        tgt_batch = tgt_batch.to(args.device)
        seg_batch = seg_batch.to(args.device)
        if feature_batch is not None:
            feature_batch = feature_batch.to(args.device)
        with torch.no_grad():   # 禁用梯度计算，进行前向传播
            if args.add_feature:
                _, logits = args.model(src_batch, tgt_batch, seg_batch, stats_feat=feature_batch)
            else:
                _, logits = args.model(src_batch, tgt_batch, seg_batch)
        pred = torch.argmax(nn.Softmax(dim=1)(logits), dim=1)   # 获取预测结果
        gold = tgt_batch        # 真实标签
        for j in range(pred.size()[0]):
            confusion[pred[j], gold[j]] += 1     # 更新混淆矩阵
            y_true.append(gold[j].cpu())     # 记录真实标签
            y_pred.append(pred[j].cpu())    # 记录预测标签
        correct += torch.sum(pred == gold).item()    # 统计正确预测的数量
        
    
    if print_confusion_matrix:  # 如果需要打印混淆矩阵
        print("Confusion matrix:")
        print(confusion)
        cf_array = confusion.numpy()
        print("Report precision, recall, and f1:")  # 计算每个类别的精确率、召回率和F1值
        eps = 1e-9
        for i in range(confusion.size()[0]):
            p = confusion[i, i].item() / (confusion[i, :].sum().item() + eps)
            r = confusion[i, i].item() / (confusion[:, i].sum().item() + eps)
            if (p + r) == 0:
                f1 = 0
            else:
                f1 = 2 * p * r / (p + r)
            print("Label {}: {:.3f}, {:.3f}, {:.3f}".format(i, p, r, f1))
        
    # 打印总体评估指标
    print("Acc. (Correct/Total): {:.4f} ({}/{}) ".format(correct / len(dataset), correct, len(dataset)))    # 准确率
    print("Macro precision: {:.4f}, Micro precision: {:.4f}, Weighted precision: {:.4f}".format(        # 各种平均方式下的精确率
        precision_score(y_true,y_pred,average='macro'), precision_score(y_true,y_pred,average='micro'), precision_score(y_true,y_pred,average='weighted')))
    print("Macro recall: {:.4f}, Micro recall: {:.4f}, Weighted recall: {:.4f}".format(     # 各种平均方式下的召回率
        recall_score(y_true,y_pred,average='macro'), recall_score(y_true,y_pred,average='micro'), recall_score(y_true,y_pred,average='weighted')))
    print("Macro f1: {:.4f}, Micro f1: {:.4f}, Weighted f1: {:.4f}".format(     # 各种平均方式下的F1值
        f1_score(y_true,y_pred,average='macro'), f1_score(y_true,y_pred,average='micro'), f1_score(y_true,y_pred,average='weighted')))
    '''宏平均值：对每个类别分别计算F1值、将所有类别的F1值相加后取平均'''
    
    return f1_score(y_true,y_pred,average='macro'), accuracy_score(y_true,y_pred),precision_score(y_true,y_pred,average='macro'),recall_score(y_true,y_pred,average='macro'),confusion,all_test   # 返回宏平均F1值和混淆矩阵

def main(config_ = False):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    finetune_opts(parser)

    parser.add_argument("--pooling", choices=["mean", "max", "first", "last"], default="first",
                        help="Pooling type.")
    
    parser.add_argument("--earlystop", type=int, default=5, help="early stop rounds.")
    parser.add_argument("--samples", type=int, default=0, help="samples.")
    parser.add_argument("--tokenizer", choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                             )

    parser.add_argument("--soft_targets", action='store_true',
                        help="Train model with logits.")
    parser.add_argument("--soft_alpha", type=float, default=0.5,
                        help="Weight of the soft targets loss.")
    
    #MOE Model Options
    parser.add_argument("--is_moe", action="store_true", help="adopt moe layer.")
    parser.add_argument("--vocab_size", type=int, required=False, help="Number of vocab.")
    parser.add_argument("--moebert_expert_dim", type=int, required=False, default=3072, help="Dim of expert,default is ffn.")
    parser.add_argument("--moebert_expert_num", type=int, required=False, help="Number of expert.")
    parser.add_argument("--moebert_route_method", choices=["gate-token", "gate-sentence", "hash-random", "hash-balance","proto"], default="hash-random",
                        help="moebert route method.")
    parser.add_argument("--moebert_route_hash_list", default=None, type=str, help="Path of moebert hash list file.")
    parser.add_argument("--moebert_load_balance", type=float, default=0.0, help="gate loss weight.")
    parser.add_argument("--add_feature", action='store_true',help="Add static Feature.")
    parser.add_argument('--feature_min', type=float, nargs='+', default=None, help='Minimum values for feature normalization')
    parser.add_argument('--feature_max', type=float, nargs='+', default=None, help='Maximum values for feature normalization')
    parser.add_argument('--config', type=bool, default=False, help="Add static Feature.")
    parser.add_argument('--only_test', action='store_true', help="not train, just test.")
    # parser.add_argument('--only_test', action='store_true', help='Only run test')
    parser.add_argument("--num_heads", type=int, required=False, default=4, help="head nums")
    parser.add_argument('--test_xingneng',action='store_true', help='test xingneng')
    args = parser.parse_args()

    args.config = config_
    if args.config:
        for key, value in config.command.items():
            setattr(args, key, value)  #将命令行参数和配置文件中的参数添加到args对象中
    
    if args.add_feature:
        args.add_feature_num = 77
    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)        #加载分类模型架构 ！！！    默认从models/bert/base_config.json中加载

    set_seed(args.seed)     #函数用于设置随机种子，确保实验的可重复性。args.seed默认为7

    # Count the number of labels.
    if args.train_path is None:
        args.labels_num = 197
    else:
        args.labels_num = count_labels_num(args.train_path) #得到label的数量
    

    
    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)    #设置分词器

    # Build classification model.
    if args.add_feature:
        model = ClassifierAddFeature(args)    #微调后模型的结构。  在预训练模型后面加上了一个分类头。
    else:
        model = Classifier(args)    #微调后模型的结构。  在预训练模型后面加上了一个分类头。

    # Load or initialize parameters.
    load_or_initialize_parameters(args, model)  #加载模型

    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)       #模型加载到设置的设备(GPU、CPU)上

    if args.train_path is None:
        args.model = model
        args.labels_num = 197
        print("No train data, only evaluate..")
        result = evaluate(args, read_dataset(args, args.dev_path))
        return
    
    # Training phase.
    trainset = read_dataset(args, args.train_path)  #token ID序列、标签、段标记 [([...], 1, [...]), ([...], 0, [...]), ...]
    random.shuffle(trainset)
    instances_num = len(trainset)   #样本数
    batch_size = args.batch_size   
    src, tgt, seg, soft_tgt,feature = get_src_tgt_seg_soft_feature(args, trainset)  #获取特征向量
    args.train_steps = int(instances_num * args.epochs_num / batch_size) + 1    #计算总训练步数

    print("Batch size: ", batch_size)
    print("The number of training instances:", instances_num)

    optimizer, scheduler = build_optimizer(args, model) #定义了训练过程中的优化器、学习率的调整策略

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp

    if torch.cuda.device_count() > 1:
        print("{} GPUs are available. Let's use them.".format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)
    args.model = model

    total_loss, result, best_result = 0.0, 0.0, 0.0
    best_result_round = 0

    loss_save_path = args.dev_path.rsplit('/', 1)[0]+"/"+"et_multihead_"+str(args.num_heads)+"_"+str(args.samples)
    
    if not args.only_test:
        for epoch in tqdm.tqdm(range(1, args.epochs_num + 1)):
            model.train()   # 设置模型为训练模式（启用dropout等）
            for i, (src_batch, tgt_batch, seg_batch, soft_tgt_batch, feature_batch) in enumerate(batch_loader(batch_size, src, tgt, seg, soft_tgt, feature)):
                loss = train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch, feature_batch)# 前向传播、反向传播、参数更新    seg_batch:torch.Size([21, 320])
                total_loss += loss.item()    # 累加损失
                if (i + 1) % args.report_steps == 0:    # 每report_steps步打印一次训练信息
                    print("Epoch id: {}, Training steps: {}, Avg loss: {:.3f}".format(epoch, i + 1, total_loss / args.report_steps))
                    total_loss = 0.0    # 重置损失累加器

            
            result = evaluate(args, read_dataset(args, args.dev_path), True)  #f1
            f1 = result[0]
            
            if not os.path.exists(loss_save_path):
                os.makedirs(loss_save_path)
            with open(loss_save_path + "/loss_100.txt", "a") as f:
                f.write("epoch {:3d},valid macro f1: {:.4f}\n".format(epoch, f1))
            if result[0] > best_result:
                best_result = result[0]
                best_result_round = epoch
                args.output_model_path = loss_save_path + "/best_model.bin"
                save_model(model, args.output_model_path)       #在验证集上找到最好的结果。
            elif epoch - best_result_round >= args.earlystop:       #连着5(args.earlystop)轮训练都没变好，就停止训练
                print("early stopping...")
                break
    if args.test_xingneng:
        n = 0
        import time
        time_start = time.time()
        all_test = 0
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.empty_cache()
        while n < 1000:
            args.output_model_path = loss_save_path + "/best_model.bin"
            print("Test set evaluation.")
            if torch.cuda.device_count() > 1:
                model.module.load_state_dict(torch.load(args.output_model_path))
            else:
                model.load_state_dict(torch.load(args.output_model_path))
            result = evaluate(args, read_dataset(args, args.test_path), True,all_test)        #使用测试集进行评估
            f1 = result[0]
            acc = result[1]
            pr = result[2]
            rc = result[3]
            all_test = result[5]
            n +=1
        time_end = time.time()
        peak_memory = torch.cuda.max_memory_allocated(args.device) / 1024**2
        print("time cost:",time_end - time_start, "test num:", all_test, f"max_mem:{peak_memory:.2f}MB")
        return
    # Evaluation phase.
    if args.test_path is not None:
        args.output_model_path = loss_save_path + "/best_model.bin"
        print("Test set evaluation.")
        if torch.cuda.device_count() > 1:
            model.module.load_state_dict(torch.load(args.output_model_path))
        else:
            model.load_state_dict(torch.load(args.output_model_path))
        result = evaluate(args, read_dataset(args, args.test_path), True)        #使用测试集进行评估
        f1 = result[0]
        acc = result[1]
        pr = result[2]
        rc = result[3]
        with open(loss_save_path + "/loss_100.txt", "a") as f:
            f.write("test macro f1: {:.4f}  acc: {:.4f} pr: {:.4f} rc: {:.4f}  best_epoch:{:4d}\n".format(f1, acc, pr, rc, best_result_round))



if __name__ == "__main__":
    config_ = os.getenv("CONFIG_", "True").lower() == "true"
    print("config_:", config_)
    main(config_)
