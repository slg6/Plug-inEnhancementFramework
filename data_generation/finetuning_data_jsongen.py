import os
import random
import shutil
import binascii
import scapy.all as scapy
from functools import reduce
from utils import *
import json,operator
from tqdm import tqdm
import pickle
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import string
from scapy.layers.tls.handshake import TLSClientHello,TLSServerHello


def dataset_extract(dataset_save_path, features, train_rate=0.8, samples=500, et=False, random_seed=42):
    """将JSON格式数据集转换为TSV格式
    
    参数:
    - dataset_save_path: 数据集保存路径
    - features: 需要提取的特征列表，如["datagram", "length", "time", "direction", "message_type"]
    """
    print("read dataset from json file.")
    # with open(dataset_save_path + "/dataset.json","r") as f:
    if random_seed != 10:
        if not et:
            with open(dataset_save_path + "/data.json","r") as f:
                dataset = json.load(f)
        else:
            with open(dataset_save_path + "/et_data.json","r") as f:
                dataset = json.load(f)
    else:
        if not et:
            with open(dataset_save_path + "/data_noquchong.json","r") as f:
                dataset = json.load(f)
        else:
            with open(dataset_save_path + "/et_data_noquchong.json","r") as f:
                dataset = json.load(f)
    random.seed(random_seed)
    for app_label in dataset.keys():
        all_sample_ids = list(dataset[app_label]["datagram"].keys())
        if samples == 0 or samples >= len(all_sample_ids):
            # dataset[app_label]["datagram"] = dict(list(dataset[app_label]["datagram"].items()))
            # dataset[app_label]["samples"] = dataset[app_label]["samples"]
            selected_ids = all_sample_ids
        else:
            selected_ids = random.sample(all_sample_ids, samples)
            # dataset[app_label]["datagram"] = dict(list(dataset[app_label]["datagram"].items())[:samples])
            # dataset[app_label]["samples"] = min(samples, dataset[app_label]["samples"])
        dataset[app_label]["datagram"] = {k: dataset[app_label]["datagram"][k] for k in selected_ids}
        dataset[app_label]["samples"] = len(selected_ids)
    # dataset_statistic = [0] * _category #源代码
    #slg
    dataset_statistic = [0] * len(dataset.keys())   #用来记录每个类别(label)的样本数量
    #slg
    data_all = []
    for app_label in dataset.keys():        # 遍历每个样本，组织特征 app_label: 0,1,2...
        # for index_sample in range(len(dataset[app_label]["length"])):
        for index_sample in dataset[app_label]["datagram"].keys():    #遍历每个样本的每个数据包
            x = []
            flag = True
            for feature in features:        #把要提取的特征加入到x中
                if len(dataset[app_label]['datagram'][index_sample]) == 0:
                    flag = False
                    continue
                x.append(dataset[app_label][feature][index_sample])  #索引从1开始
            if flag:
                x.append(int(app_label))    #x:特征1、特征2...、类别名
                dataset_statistic[int(app_label)]+=1    #该类别的样本数加1
                data_all.append(x)
    data = pd.DataFrame(data_all,columns=features+['label'])


    print("category flow")
    for index in range(len(dataset_statistic)):     #输出各个类别的样本数
        print("%s\t%d" % (index, dataset_statistic[index]))
    print("all\t%d" % (sum(dataset_statistic)))
     
	# split train set and test set
    data_train, data_test = train_test_split(data, test_size=1-train_rate, random_state=random_seed,stratify=data["label"])
    # split validate set and test set
    data_val, data_test = train_test_split(data_test, test_size=0.5, random_state=random_seed,stratify=data_test["label"])

    print("label number of train: {}, val: {}, test: {}.".format(len(data_train['label'].value_counts()), len(data_val['label'].value_counts()),len(data_test['label'].value_counts()) ))

    data_train = data_train.reset_index(drop=True)
    data_val = data_val.reset_index(drop=True)
    data_test = data_test.reset_index(drop=True)

    dataset_save_path += "/" + str(train_rate) + "/"
    if not os.path.exists(dataset_save_path):
        os.mkdir(dataset_save_path)

    # save bytes to tsv     训练集、验证集、测试集 8：1：1
    # write_dataset_tsv(data_train['datagram'], data_train['label'], dataset_save_path, "train_"+str(samples))
    # write_dataset_tsv(data_test['datagram'], data_test['label'], dataset_save_path, "test_"+str(samples))
    # write_dataset_tsv(data_val['datagram'], data_val['label'], dataset_save_path, "valid_"+str(samples))
    samples_str = str(samples)
    samples_str = samples_str + "_" + str(random_seed) if random_seed!=42 else samples_str
    if "feature" not in features:       #nofeature
        if not et: 
            write_dataset_tsv(data_train['datagram'], data_train['label'], dataset_save_path, "train_"+samples_str)
            write_dataset_tsv(data_test['datagram'], data_test['label'], dataset_save_path, "test_"+samples_str)
            write_dataset_tsv(data_val['datagram'],  data_val['label'], dataset_save_path, "valid_"+samples_str)
        else:
            write_dataset_tsv(data_train['datagram'],data_train['label'], dataset_save_path, "et_train_"+samples_str)
            write_dataset_tsv(data_test['datagram'], data_test['label'], dataset_save_path, "et_test_"+samples_str)
            write_dataset_tsv(data_val['datagram'], data_val['label'], dataset_save_path, "et_valid_"+samples_str)
    else:
        if not et: 
            write_dataset_tsv_feature(data_train['datagram'], data_train['feature'], data_train['label'], dataset_save_path, "train_"+samples_str)
            write_dataset_tsv_feature(data_test['datagram'], data_test['feature'], data_test['label'], dataset_save_path, "test_"+samples_str)
            write_dataset_tsv_feature(data_val['datagram'], data_val['feature'], data_val['label'], dataset_save_path, "valid_"+samples_str)
        else:
            write_dataset_tsv_feature(data_train['datagram'], data_train['feature'], data_train['label'], dataset_save_path, "et_train_"+samples_str)
            write_dataset_tsv_feature(data_test['datagram'], data_test['feature'], data_test['label'], dataset_save_path, "et_test_"+samples_str)
            write_dataset_tsv_feature(data_val['datagram'], data_val['feature'], data_val['label'], dataset_save_path, "et_valid_"+samples_str)
    print("finish generating pre-train's datagram dataset.\nPlease check in %s" % dataset_save_path)

def enhance_based_tsv(path,filename,new_file_prefix,enhance_factor=1):
    dataset  = []
    columns = {}
    with open(path+filename, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):      #循环读取数据包内容
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line[:-1].split("\t")
            tgt = int(line[columns["label"]])
            text_a = line[columns["text_a"]]
            feature = line[columns["feature"]]
            text_list = text_a.split("[SEP]")[1:]
            for _ in range(enhance_factor):
                # IPID:4, src:12, dst: 16, sport:20, dport:22, seq:24, ack:28
                IP,proto,first_forward_datagrams,first_backward_datagrams = None, None, None, None
                datagramss = []
                for i in range(len(text_list)):
                    pac = text_list[i]          #该流的第i个数据包
                    datagrams = pac.split(" ")[1:-1]    #第i个数据包由字符串转化为列表，四个字符为一个元素
                    datagramss.append(datagrams)
                    if i==0:        #仅用第一个数据包就可以进行协议判断
                        if datagrams[0][0]=="4":        #ipv4
                            IP = 4
                            if datagrams[9][:2]=="06": proto = 6    #TCP
                            elif datagrams[9][:2]=="11": proto = 17 #UDP
                        elif datagrams[0][0]=="6":      #ipv6
                            IP = 6
                            if datagrams[6][:2]=="06": proto = 6
                            elif datagrams[6][:2]=="11": proto = 17
                        src = datagrams[12:16]      #源地址
                        first_forward_datagrams = datagrams #第一个数据包
                    if datagrams[12:16]!=src and first_backward_datagrams is None:  #第一个反向数据包
                        first_backward_datagrams = datagrams
                
                if IP==None or proto==None:     #无法判断的ip和协议就跳过
                    print(line)
                    return

                if IP==4:
                    rsrc = random_field(32)
                    rdst = random_field(32)
                    rsrcid = random_field(16)       #在IPv4头部中，IP标识(IP ID)是一个16位的字段，用于数据包分片和重组
                    rdstid = random_field(16)
                elif IP==6:         #ipv6不进行处理
                    # print("IPV6 is waiting to process")
                    continue
                if proto==6:
                    rsrcp = random_field(16)
                    rdstp = random_field(16)
                    rsrcseq = random_field(32)
                    rdstseq = random_field(32)
                elif proto==17:
                    rsrcp = random_field(16)
                    rdstp = random_field(16)
                #如305419896 hex转为16进制字符"0x12345678" [2:]得到12345678 zfill(8)填充成8位 123 -> 00000123
                forward_4tstr = hex(rsrc)[2:].zfill(8) + hex(rdst)[2:].zfill(8) + hex(rsrcp)[2:].zfill(4) + hex(rdstp)[2:].zfill(4)
                backward_4tstr = hex(rdst)[2:].zfill(8) + hex(rsrc)[2:].zfill(8) + hex(rdstp)[2:].zfill(4) + hex(rsrcp)[2:].zfill(4)
                srcipid = int(first_forward_datagrams[4], 16)
                if first_backward_datagrams is not None:
                    dstipid = int(first_backward_datagrams[4], 16)
                if len(first_forward_datagrams) < 31:
                    continue
                srcseq = int(first_forward_datagrams[24]+first_forward_datagrams[26], 16)   # 源序列号
                srcack = int(first_forward_datagrams[28]+first_forward_datagrams[30], 16)   # 源确认号
                if first_backward_datagrams is not None:
                    dstseq = int(first_backward_datagrams[24]+first_backward_datagrams[26], 16) # 目标序列号
                elif srcack!=0:
                    dstseq = srcack
                else:
                    # print("cant process dstseq...")
                    pass
                #print(hex(srcseq),hex(dstseq),hex(rsrcseq),hex(rdstseq))
                
                #print(forward_4tstr, backward_4tstr)   
                for i in range(len(datagramss)):
                    # print("------")
                    # print(datagramss[i])
                    if datagramss[i][12:16]==src: #forward
                        datagramss[i][11] = datagramss[i][11][:2] + forward_4tstr[:2]
                        cc = 12
                        for elm in bigram_generation(forward_4tstr,token_len=len(forward_4tstr)/2).split(" ")[:-1]:
                            datagramss[i][cc] = elm
                            cc += 1
                        datagramss[i][cc] = forward_4tstr[-2:] + datagramss[i][cc][2:4]
                        # handle IPID
                        if IP==4:
                            if srcipid != 0:
                                temp = hex((int(datagramss[i][4],16) - srcipid + rsrcid)%(2**16))[2:].zfill(4)
                                datagramss[i][4] = temp
                                datagramss[i][3] = datagramss[i][3][:2] + temp[:2]
                                datagramss[i][5] = temp[2:] + datagramss[i][5][2:]
                        # handle seq
                        if proto==6:
                            tempsrcseq = hex((rsrcseq + int(datagramss[i][24]+datagramss[i][26], 16) - srcseq)%(2**32))[2:].zfill(8)
                            datagramss[i][23] = datagramss[i][23][:2] + tempsrcseq[:2]
                            cc = 24
                            for elm in bigram_generation(tempsrcseq,len(tempsrcseq)/2).split(" ")[:-1]:
                                datagramss[i][cc] = elm
                                cc += 1
                            datagramss[i][cc] = tempsrcseq[-2:] + datagramss[i][cc][2:4]
                            # handle ack
                            if int(datagramss[i][28]+datagramss[i][30], 16)!=0 and dstseq:
                                tempsrcack = hex((rdstseq + int(datagramss[i][28]+datagramss[i][30], 16) - dstseq)%(2**32))[2:].zfill(8)
                                datagramss[i][27] = datagramss[i][27][:2] + tempsrcack[:2]
                                cc = 28
                                for elm in bigram_generation(tempsrcack,len(tempsrcack)/2).split(" ")[:-1]:
                                    datagramss[i][cc] = elm
                                    cc += 1
                                datagramss[i][cc] = tempsrcack[-2:] + datagramss[i][cc][2:4]
                        
                    else:
                        datagramss[i][11] = datagramss[i][11][:2] + backward_4tstr[:2]
                        cc = 12
                        for elm in bigram_generation(backward_4tstr,token_len=len(backward_4tstr)/2).split(" ")[:-1]:
                            datagramss[i][cc] = elm
                            cc += 1
                        datagramss[i][cc] = backward_4tstr[-2:] + datagramss[i][cc][2:4]
                        # handle IPID
                        if IP==4:
                            if dstipid != 0:
                                temp = hex((int(datagramss[i][4],16) - dstipid + rdstid)%(2**16))[2:].zfill(4)
                                datagramss[i][4] = temp
                                datagramss[i][3] = datagramss[i][3][:2] + temp[:2]
                                datagramss[i][5] = temp[2:] + datagramss[i][5][2:]
                        # handle seq
                        if proto==6:
                            if dstseq:
                                tempdstseq = hex((rdstseq + int(datagramss[i][24]+datagramss[i][26], 16) - dstseq)%(2**32))[2:].zfill(8)
                                datagramss[i][23] = datagramss[i][23][:2] + tempdstseq[:2]
                                cc = 24
                                for elm in bigram_generation(tempdstseq,len(tempdstseq)/2).split(" ")[:-1]:
                                    datagramss[i][cc] = elm
                                    cc += 1
                                datagramss[i][cc] = tempdstseq[-2:] + datagramss[i][cc][2:4]
                            # handle ack
                            if int(datagramss[i][28]+datagramss[i][30], 16)!=0:
                                tempdstack = hex((rsrcseq + int(datagramss[i][28]+datagramss[i][30], 16) - srcseq)%(2**32))[2:].zfill(8)
                                datagramss[i][27] = datagramss[i][27][:2] + tempdstack[:2]
                                cc = 28
                                for elm in bigram_generation(tempdstack,len(tempdstack)/2).split(" ")[:-1]:
                                    datagramss[i][cc] = elm
                                    cc += 1
                                datagramss[i][cc] = tempdstack[-2:] + datagramss[i][cc][2:4]
                    #print(datagramss[i])
                
                newtext_a = ''
                for i in range(len(datagramss)):
                    if newtext_a!='': #2024.4.23 add
                        newtext_a += ' '
                    newtext_a += '[SEP]'
                    for j in range(len(datagramss[i])):
                        if newtext_a!='':
                            newtext_a += ' '
                        newtext_a += datagramss[i][j]
                        
                dataset.append([newtext_a, feature,tgt])     #datagram  label

    dataset = pd.DataFrame(dataset,columns=['datagram', 'feature','label'])
    dataset = dataset.sample(frac = 1)
    # print(dataset.head())
    write_dataset_tsv_feature(dataset['datagram'], dataset['feature'], dataset['label'], path, new_file_prefix)
