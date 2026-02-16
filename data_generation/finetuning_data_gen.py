import os
import random
import shutil
import binascii
import scapy.all as scapy
from functools import reduce
from flowcontainer.extractor import extract
from utils import *
import json,operator
from tqdm import tqdm
import pickle
import multiprocessing as mp
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import pandas as pd
from sklearn.model_selection import train_test_split
import string


def random_tcp_ts_option(packets):
    src_ts = None   #源端的时间戳基准值
    dst_ts = None   #目标端的时间戳基准值
    random_src_ts = random_field(32)
    random_dst_ts = random_field(32)
    src_port = None
    for packet in packets:
        if packet.haslayer(scapy.TCP):
            tcp_options = [list(option) for option in packet['TCP'].options]    #TCP选项列表
            for option in tcp_options:
                if option[0] == 'Timestamp':
                    if src_port==None:
                        src_port = packet['TCP'].sport
                        src_ts = option[1][0]
                    if option[1][1]!=0 and dst_ts==None:
                        dst_ts = option[1][1]
                    if packet['TCP'].sport == src_port:
                        if option[1][1]!=0:
                            new_src_ts = (random_src_ts + option[1][0]-src_ts) & 0xFFFFFFFF #确保值不超过int32
                            new_dst_ts = (random_dst_ts + option[1][1]-dst_ts) & 0xFFFFFFFF
                            option[1] = (new_src_ts, new_dst_ts)
                        else:
                            new_src_ts = (random_src_ts + option[1][0]-src_ts) & 0xFFFFFFFF
                            option[1] = (random_src_ts + option[1][0]-src_ts, 0)
                    else:
                        if dst_ts==None:
                            dst_ts = option[1][0]
                        if option[1][1]!=0:
                            new_src_ts = (random_dst_ts + option[1][0]-dst_ts) & 0xFFFFFFFF
                            new_dst_ts = (random_src_ts + option[1][1]-src_ts) & 0xFFFFFFFF
                            option[1] = (new_src_ts, new_dst_ts)
                        else:
                            new_src_ts = (random_dst_ts + option[1][0]-dst_ts) & 0xFFFFFFFF
                            option[1] = (new_src_ts, 0)

            packet['TCP'].options = [tuple(option) for option in tcp_options]
    return packets

def random_tls_sni():
    # We're using few bytes and won't get to the sni field
    # server name(sni) is a variable-length field, modifying it triggers a series of length modifications, ranging from tls extension length, tls length, IP length, and even packet ack.
    scapy.load_layer("tls")
    from scapy.layers.tls.handshake import TLSClientHello,TLSServerHello
    from scapy.layers.tls.extensions import TLS_Ext_ServerName
    packets = scapy.rdpcap("1.pcap")
    count = 0
    for packet in packets:
        # change server name
        print(count)
        count+=1
        if packet.haslayer(TLSClientHello):
            tls_client_hello = packet[TLSClientHello]
            tls_client_hello.show()
            print(packet['IP'].len,packet[TLS].len,tls_client_hello.msglen,tls_client_hello.extlen)
            add = 0
            if tls_client_hello.ext==None:
                continue
            for ext in tls_client_hello.ext:
                # Check for Server Name extension
                if isinstance(ext, TLS_Ext_ServerName):
                    for server_name in ext.servernames:
                        random_length = random.randint(10, 25) #random length
                        #random_length = server_name.namelen #keep length
                        print(random_length)
                        # ramdom server name
                        random_server_name = ''.join(random.choices(string.ascii_lowercase + string.digits, k=random_length))
                        print(random_server_name)
                        server_name.servername = random_server_name.encode("UTF-8")
                        add += random_length - server_name.namelen
                        server_name.namelen = random_length
                        server_name.nametype = 0
                    
                    print("add: ", add)
                    ext.len += add
                    ext.servernameslen += add
                
            tls_client_hello.extlen +=add
            tls_client_hello.msglen +=add
            packet[TLS].len += add
            packet['IP'].len += add
        
        #change tls1.2 timestamps
        if packet.haslayer(TLSClientHello):
            packet[TLSClientHello].gmt_unix_time = random_field(32)
        if packet.haslayer(TLSServerHello):
            packet[TLSServerHello].gmt_unix_time = random_field(32)

    scapy.wrpcap("random_sni.pcap", packets)

def random_ip_port(packets:scapy.PacketList):
    if len(packets) > 0:
        if scapy.IP in packets[0]:
            client_ip = packets[0][scapy.IP].src
            server_ip = packets[0][scapy.IP].dst
            r_client_ip = random_ipv4()
            r_server_ip = random_ipv4()
        elif scapy.IPv6 in packets[0]:
            client_ip = packets[0][scapy.IPv6].src
            server_ip = packets[0][scapy.IPv6].dst
            r_client_ip = random_ipv6()
            r_server_ip = random_ipv6() 
            
        else:
            print("other L3 protocol")
        r_client_port = random_field(16)
        r_server_port = random_field(16)
    else:
        print("No packet in the pcap file")
        return -1

    for packet in packets:
        if scapy.IP in packet:
            is_client = packet[scapy.IP].src==client_ip
            packet[scapy.IP].src = r_client_ip if is_client else r_server_ip
            packet[scapy.IP].dst = r_server_ip if is_client else r_client_ip
            if scapy.TCP in packet:
                packet[scapy.TCP].sport = r_client_port if is_client else r_server_port
                packet[scapy.TCP].dport = r_server_port if is_client else r_client_port
            if scapy.UDP in packet:
                packet[scapy.UDP].sport = r_client_port if is_client else r_server_port
                packet[scapy.UDP].dport = r_server_port if is_client else r_client_port
        if scapy.IPv6 in packet:
            is_client = packet[scapy.IPv6].src==client_ip
            packet[scapy.IPv6].src = r_client_ip if is_client else r_server_ip
            packet[scapy.IPv6].dst = r_server_ip if is_client else r_client_ip
            if scapy.TCP in packet:
                packet[scapy.TCP].sport = r_client_port if is_client else r_server_port
                packet[scapy.TCP].dport = r_server_port if is_client else r_client_port
            if scapy.UDP in packet:
                packet[scapy.UDP].sport = r_client_port if is_client else r_server_port
                packet[scapy.UDP].dport = r_server_port if is_client else r_client_port
    
    return packets

def random_tls_randomtime(packets:scapy.PacketList):
    for packet in packets:
        if packet.haslayer(TLSClientHello):
            packet[TLSClientHello].gmt_unix_time = random_field(32)
        if packet.haslayer(TLSServerHello):
            packet[TLSServerHello].gmt_unix_time = random_field(32)
    return packets

from scapy.all import  Ether, IP
def add_ethernet_header(input_pcap):
    # 读取原始 pcap 文件
    packets = input_pcap
    
    # 创建一个新的包列表
    new_packets = []
    # 遍历每个包
    for packet in packets:
        if Ether not in packet:
            if IP in packet:
                # 创建一个以太网帧头
                # 这里使用了虚拟的 MAC 地址，你可以根据需要修改
                ether = Ether(src="00:11:22:33:44:55", dst="66:77:88:99:AA:BB")
                
                # 将以太网帧头添加到 IP 数据包之前
                new_packet = ether / packet
                new_packets.append(new_packet)
            else:
                # 如果不是 IP 数据包，直接添加到列表中
                new_packets.append(packet)
        else:
            # 如果已经有以太网帧头，直接添加到列表中
            new_packets.append(packet)
    return new_packets
    
def extract_flow_features(flow_path, select_packet_len, enhance_factor=1, start_index=76, max_packets=10):
    """
    提取单个流的特征，包括所有类型的数据包。默认每个流提取前10个包的信息。
    """
    try:
        # 读取数据包
        # original_packets = scapy.rdpcap(flow_path)
        original_packets = []
        n = max_packets #每个流读取n个包
        with scapy.PcapReader(flow_path) as reader:
            for i, pkt in enumerate(reader):
                if i >= n:
                    break
                original_packets.append(pkt)
        if len(original_packets) == 0:
            return None
        original_packets = original_packets[:max_packets]
        original_packets = add_ethernet_header(original_packets)
        enhanced_features = {}
        # for enhance_id in range(enhance_factor):
        # for enhance_id in tqdm(range(enhance_factor), desc="数据增强", unit="次", leave=False):
        for enhance_id in range(enhance_factor):
            packets = original_packets.copy()
            # 初始化特征列表
            flow_features = {}
            packet_index = 1
            
            # 获取基本特征
            packet_length = []
            packet_time = []
            packet_direction = []
            packet_message_type = []
            
            # 先获取第一个包的信息作为基准
            first_packet = packets[0]
            first_src_ip = first_packet[scapy.IP].src if scapy.IP in first_packet else None #'10.22.22.2'
            
            # 提取每个包的基本信息
            # for packet in packets:
            # for packet in tqdm(packets, desc=f"{enhance_id}次处理{flow_path}数据包", unit="包", leave=False):
            for packet in packets:
                # 1. 提取时间戳
                packet_time.append(float(packet.time))  #float(packet.time)：1471525663.80894
                
                # 2. 提取长度
                pkt_len = len(packet)       #74
                packet_length.append(pkt_len)
                
                # 3. 确定方向 (与第一个包比较源IP)
                if scapy.IP in packet:
                    direction = 1 if packet[scapy.IP].src == first_src_ip else -1
                else:
                    direction = 1  # 默认方向
                packet_direction.append(direction)
                
                # 4. 提取协议类型作为消息类型
                if scapy.TCP in packet:
                    msg_type = 6  # TCP
                elif scapy.UDP in packet:
                    msg_type = 17  # UDP
                elif scapy.ICMP in packet:
                    msg_type = 1  # ICMP
                elif scapy.ARP in packet:
                    msg_type = 2054  # ARP
                else:
                    msg_type = 0  # 其他协议
                packet_message_type.append(msg_type)
            
            # 随机化处理
            try:
                packets = random_ip_port(packets)     # 1. 随机化IP地址和端口号
            except Exception as e:
                print(f"\nWarning: Error in random_ip_port for {flow_path}: {e}")
            try:
                packets = random_tcp_ts_option(packets) # 2. 随机化TCP时间戳选项
            except Exception as e:
                print(f"\nWarning: Error in random_tcp_ts_option for {flow_path}: {e}")
            try:
                packets = random_tls_randomtime(packets)    # 3. 随机化TLS握手时间
            except Exception as e:
                print(f"\nWarning: Error in random_tls_randomtime for {flow_path}: {e}")
            # 提取每个包的特征
            # for i, packet in enumerate(packets):
            # for i, packet in enumerate(tqdm(packets, desc="提取特征", unit="包", leave=False)):
            for i, packet in enumerate(packets):
                # 提取字节内容
                packet_data = packet.copy()
                data = binascii.hexlify(bytes(packet_data))
                # packet_bytes = data.decode()[start_index:start_index+2*select_packet_len]
                packet_bytes = data.decode()[start_index:]  #提取的时候区别提取，用的时候在进行截取
                flow_data_string = bigram_generation(packet_bytes.strip(), token_len=len(packet_bytes.strip()), flag = True)
                # 组织单个包的特征
                flow_features[str(packet_index)] = [
                    packet_time[i],          # 时间戳
                    flow_data_string,            # 包内字节
                    packet_direction[i],     # 方向
                    packet_length[i],        # 长度
                    packet_message_type[i]   # 消息类型
                ]
                packet_index += 1
            # 将这一轮增强的结果存入enhanced_features
            enhanced_features[f"enhance_{enhance_id}"] = flow_features
        return enhanced_features
            
    except Exception as e:
        print(f"Error processing {flow_path}: {e}")
        return None

def generation_multiP(dataset_path, samples, select_packet_len, enhance_factor=1,start_index=76, max_packets=10, trace_max_num = -1, et=None):
    """生成数据集
    
    Args:
        dataset_path: 数据集根目录
        samples: 每个类别最大样本数
        select_packet_len: 选择的包内字节长度
        start_index: 开始提取的字节索引
    """
    if et is None:
        output_file = os.path.join(dataset_path, f"{os.path.basename(dataset_path)}_data_enhance{str(enhance_factor)}.json") #'../../dataPcap/idi/idi_data.json'
    else:
        output_file = os.path.join(dataset_path, f"{os.path.basename(dataset_path)}_data_enhance{str(enhance_factor)}_{et}.json")
        start_index = 76
        print("et模式，start_index设置为76")
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            dataset = json.load(f)
    else:
        dataset = {}
    
    # dataset = {}
    categories = [cat for cat in os.listdir(dataset_path) 
                 if os.path.isdir(os.path.join(dataset_path, cat))]
    # 遍历第一层：类别目录
    echo = 0
    batch = 10000 #10000个踪迹保存一次
    trace_num = 0
    for category in tqdm(categories, desc="处理类别", unit="类"):
    # for category in categories:
    # for category in os.listdir(dataset_path):   #category:'WeMoSwitch2'
        category_path = os.path.join(dataset_path, category)    #'../../dataPcap/idi/WeMoSwitch2'
        if not os.path.isdir(category_path):
            print(f"{category_path}不是目录跳过")
            continue
            
        # print(f"Processing category: {category}")
        if category not in dataset:
            dataset[category] = {}
        
        traces = [trace for trace in os.listdir(category_path) if trace.startswith('flow_')]  
        # 遍历第二层：踪迹目录
        # for trace in os.listdir(category_path): #trace:'flow_Setup-C-2-STA'
        #     if not trace.startswith('flow_'):
        #         continue
        for trace in tqdm(traces, desc=f"处理{category}的踪迹", unit="踪迹", leave=False):
        # for trace in traces:
            # 跳过已处理的踪迹
            if trace in dataset[category]:
                print(f"跳过已处理的踪迹: {category}/{trace}")
                continue
            trace_path = os.path.join(category_path, trace) #'../../dataPcap/idi/WeMoSwitch2/flow_Setup-C-2-STA'
            #debug
            # if '../../dataPcap_flow_/andro_300s/Adware/flow_27_split_00004_20160920115129' not in trace_path:
            #     continue
            if trace_max_num != -1 and trace_num == trace_max_num:
                print(f"{category}提取踪迹数量已达到{str(trace_max_num)}")
                trace_num = 0
                break
            trace_num += 1
                

            # 遍历第三层：流文件
            processed_flows = 0
            flows = [f for f in os.listdir(trace_path) if f.endswith('.pcap')]
            if len(flows) == 0:
                continue
            # for flow in os.listdir(trace_path): #'Setup-C-2-STA.pcap.TCP_10-22-22-2_38785_54-243-187-195_443.pcap'
            #     if not flow.endswith('.pcap'):
            #         continue
            dataset[category][trace] = {}
            for flow in tqdm(flows, desc=f"处理{trace}的流文件", unit="流", leave=False):
            # for flow in flows:
                # if "27_split_00004_20160920115129.pcap.TCP_192-168-10-143_59599_199-212-24-180_80.pcap" not in flow:
                #     continue
                if processed_flows >= samples:
                    break
                flow_path = os.path.join(trace_path, flow)  #'../../dataPcap/idi/WeMoSwitch2/flow_Setup-C-2-STA/Setup-C-2-STA.pcap.TCP_10-22-22-2_38785_54-243-187-195_443.pcap'
                features = extract_flow_features(
                    flow_path, 
                    select_packet_len, 
                    enhance_factor,
                    start_index,
                    max_packets
                )
                if features:
                     # 将增强后的多份特征都添加到数据集中
                    for enhance_id, enhanced_feature in features.items():
                        flow_name = f"{flow}_{enhance_id}"
                        dataset[category][trace][flow_name] = enhanced_feature
                        processed_flows += 1
            echo += 1
            if echo > batch:
                print(f"\n保存处理进度: {category}/{trace}")
                with open(output_file, 'w') as f:
                    json.dump(dataset, f, indent=4)
                echo = 0
                    
    # # 保存数据集
    # output_file = os.path.join(dataset_path, f"{os.path.basename(dataset_path)}_data.json") #'../../dataPcap/idi/idi_data.json'
    # with open(output_file, 'w') as f:
    #     json.dump(dataset, f, indent=4)
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=4)
    print(f"Dataset saved to: {output_file}")
    
    return dataset


def convert_splitcap(pcapng_path, is_pcap_label=False):
    # pcapng_path: the path of pcapng files (if the traffic is the pacp type, pcapng_path = pcap_path)
    # pcap_path: the path of pcap files
    # pcap_split_path: the path of splited pcap files
    # pcapng to pcap
    """
    将pcapng文件转换为pcap格式，并进行流量分割和清理
    
    参数:
        pcapng_path: pcapng文件路径（如果是pcap格式，则与pcap_path相同）
        is_pcap_label: 是否使用pcap文件名作为标签
    
    处理流程:
    1. 格式转换：pcapng -> pcap
    2. 流量分割：将大的pcap文件分割成小的会话流
    3. 数据清理：
       - 移除小于2KB的数据包（可能是不完整的会话）
       - 重新分割大于10MB的数据包（避免单个文件过大）
       - 移除样本数少于10个的类别
    """
    for parent, dirs, files in os.walk(pcapng_path):
        for file in files:
            # 只处理.pcapng文件
            if file.endswith('.pcapng'):
                input_file = os.path.join(parent, file)
                output_file = os.path.join(parent, file.replace('.pcapng', '.pcap'))
                cmd = f"editcap -F pcap {input_file} {output_file}"
                # print(f"执行转换: {cmd}")
                os.system(cmd)
                os.remove(input_file)  
            else:
                continue
                # input_file = os.path.join(parent, file)
                # output_file = os.path.join(parent, file)
                # print(input_file, "    ", output_file)
    # 2. 获取所有类别目录
    label_dirs = []
    for parent, dirs, files in os.walk(pcapng_path):
        label_dirs.extend(dirs)     #['WeMoSwitch2', 'D-LinkHomeHub', 'HomeMaticPlug', 'WeMoLink', 'HueBridge', 'WeMoInsightSwitch2', 'D-LinkSensor', 'MAXGateway', 'Withings', 'D-LinkDoorSensor', 'EdnetGateway', 'Aria', 'D-LinkCam', 'EdimaxPlug1101W', 'SmarterCoffee', 'EdnetCam1', 'D-LinkSwitch', 'D-LinkDayCam', 'EdimaxCam2', 'D-LinkWaterSensor', 'WeMoSwitch', 'D-LinkSiren', 'TP-LinkPlugHS110', 'TP-LinkPlugHS100', 'HueSwitch', 'EdnetCam2', 'WeMoInsightSwitch', 'Lightify', 'iKettle2', 'EdimaxPlug2101W', 'EdimaxCam1']
        break
    print(f"发现类别数: {len(label_dirs)}") #31
    # split pcap
    for label_dir in label_dirs:
        label_path = os.path.join(pcapng_path, label_dir)   #'../../dataPcap/idi/WeMoSwitch2'
        for parent, dirs, files in os.walk(label_path): #parent:'../../dataPcap/idi/WeMoSwitch2' dirs:[] files:['Setup-C-5-STA.pcap', 'Setup-C-4-STA.pcap', 'Setup-C-1-STA.pcap', 'Setup-C-2-STA.pcap', '_iotdevice-mac.txt', 'Setup-C-3-STA.pcap']
            for file in files:
                if file.endswith('.pcap'):
                    flow_dir = os.path.join(label_path, f"flow_{file[:-5]}")    #'../../dataPcap/idi/WeMoSwitch2/flow_Setup-C-5-STA'
                    input_pcap = os.path.join(parent, file)#'../../dataPcap/idi/WeMoSwitch2/Setup-C-5-STA.pcap'
                    # 检查目标文件夹是否存在且不为空
                    if os.path.exists(flow_dir) and os.listdir(flow_dir):
                        # print(f"目标文件夹{flow_dir}不为空，跳过分割")
                        os.remove(input_pcap)
                        # print(f"删除原始pcap文件: {input_pcap}")
                        continue
                    
                    os.makedirs(flow_dir, exist_ok=True)

                    # 分割pcap文件
                    split_cap(input_pcap, output_dir=flow_dir)
                    
                    # 处理分割后的流文件
                    # for flow_file in os.listdir(flow_dir):
                    #     flow_path = os.path.join(flow_dir, flow_file)#'../../dataPcap/idi/WeMoSwitch2/flow_Setup-C-4-STA/Setup-C-4-STA.pcap.TCP_10-22-22-2_42527_173-194-72-188_443.pcap'
                    #     file_size = float(size_format(os.path.getsize(flow_path)))
                        
                    #     # 1. 删除小于2KB的文件
                    #     if file_size < 2:
                    #         os.remove(flow_path)
                    #         continue
                            
                    #     # 2. 重新分割大于10MB的文件
                    #     if file_size > 10240:
                    #         # print(f"分割大文件: {flow_path}")
                    #         cmd = f"editcap -i 300 {flow_path} {flow_path}"
                    #         os.system(cmd)
                    os.remove(input_pcap)
                    # print(f"删除原始pcap文件: {input_pcap}")
                    if not os.listdir(flow_dir):
                        os.rmdir(flow_dir)
                        # print(f"删除空目录: {flow_dir}")

            break
    # remove class that has less flow
    all_flows = []
    removed_dirs = []
    
    # 遍历每个类别目录
    for label_dir in label_dirs:
        label_path = os.path.join(pcapng_path, label_dir)#'../../dataPcap/idi/WeMoSwitch2'
        flow_dirs = [d for d in os.listdir(label_path) if d.startswith('flow_')]#['flow_Setup-C-2-STA', 'flow_Setup-C-1-STA', 'flow_Setup-C-3-STA', 'flow_Setup-C-4-STA', 'flow_Setup-C-5-STA']
        total_flows = 0
        
        # 统计该类别下所有flow目录中的样本总数
        for flow_dir in flow_dirs:
            flow_path = os.path.join(label_path, flow_dir)#'../../dataPcap/idi/WeMoSwitch2/flow_Setup-C-2-STA'
            flow_count = len([f for f in os.listdir(flow_path) if f.endswith('.pcap')])#25
            total_flows += flow_count
            
        print(f"{label_dir}: {total_flows} 个样本")
        
        # 如果样本数小于10，删除整个类别目录
        if total_flows < 10:
            print(f"移除类别 {label_dir}: 样本数量({total_flows})不足10")
            shutil.rmtree(label_path)
            removed_dirs.append(label_dir)
        else:
            all_flows.append(total_flows)   #[129, 885, 20, 1035, 3677, 76, 688, 97, 112, 123, 179, 100, 377, 261, 42, 33, 611, 135, 45, 678, 318, 675, 154, 160, 3383, 28, 582, 120, 40, 235, 67]
    
    # 从label_dirs中移除已删除的目录
    for dir_name in removed_dirs:
        label_dirs.remove(dir_name)
    
    print(f"处理完成! 总样本数: {sum(all_flows)}, 剩余类别数: {len(label_dirs)}")

def dataset_extract(dataset_save_path, features):       #nofeature
    """将JSON格式数据集转换为TSV格式
    
    参数:
    - dataset_save_path: 数据集保存路径
    - features: 需要提取的特征列表，如["datagram", "length", "time", "direction", "message_type"]
    """
    print("read dataset from json file.")
    with open(dataset_save_path + "/dataset.json","r") as f:
        dataset = json.load(f)
    
    # dataset_statistic = [0] * _category #源代码
    #slg
    dataset_statistic = [0] * len(dataset.keys())   #用来记录每个类别(label)的样本数量
    #slg
    data_all = []
    for app_label in dataset.keys():        # 遍历每个样本，组织特征
        for index_sample in range(len(dataset[app_label]["length"])):
            x = []
            for feature in features:        #把要提取的特征加入到x中
                x.append(dataset[app_label][feature][str(index_sample+1)])
            x.append(int(app_label))    #x:特征1、特征2...、类别名
            dataset_statistic[int(app_label)]+=1    #该类别的样本数加1
            data_all.append(x)
    data = pd.DataFrame(data_all,columns=features+['label'])


    print("category flow")
    for index in range(len(dataset_statistic)):     #输出各个类别的样本数
        print("%s\t%d" % (index, dataset_statistic[index]))
    print("all\t%d" % (sum(dataset_statistic)))
     
	# split train set and test set
    data_train, data_test = train_test_split(data, test_size=0.2, random_state=41,stratify=data["label"])
    # split validate set and test set
    data_val, data_test = train_test_split(data_test, test_size=0.5, random_state=42,stratify=data_test["label"])

    print("label number of train: {}, val: {}, test: {}.".format(len(data_train['label'].value_counts()), len(data_val['label'].value_counts()),len(data_test['label'].value_counts()) ))

    data_train = data_train.reset_index(drop=True)
    data_val = data_val.reset_index(drop=True)
    data_test = data_test.reset_index(drop=True)

    if not os.path.exists(dataset_save_path+"dataset/"):
        os.mkdir(dataset_save_path+"dataset/")

    #save features to .pkl
    # with open(os.path.join(dataset_save_path + "dataset/", 'train.pkl'),"wb") as f:
    #     pickle.dump(data_train,f)
    # with open(os.path.join(dataset_save_path + "dataset/", 'test.pkl'),"wb") as f:
    #     pickle.dump(data_test,f)
    # with open(os.path.join(dataset_save_path + "dataset/", 'valid.pkl'),"wb") as f:
    #     pickle.dump(data_val,f)

    # save bytes to tsv     训练集、验证集、测试集 8：1：1
    write_dataset_tsv(data_train['datagram'], data_train['label'], dataset_save_path+"dataset/", "train")
    write_dataset_tsv(data_test['datagram'], data_test['label'], dataset_save_path+"dataset/", "test")
    write_dataset_tsv(data_val['datagram'], data_val['label'], dataset_save_path+"dataset/", "valid")
    print("finish generating pre-train's datagram dataset.\nPlease check in %s" % dataset_save_path+"dataset/")

def enhance_based_tsv(path,filename,new_file_prefix,enhance_factor=1):
    # path: the tsv path
    # filenmae: the name of tsv path
    # new_file_prefix: the prefix of enhanced tsv
    # enhance_factor: augmentation factor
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
                    print("IPV6 is waiting to process")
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
                    print("cant process dstseq...")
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
                        
                dataset.append([newtext_a,tgt])     #datagram  label

    dataset = pd.DataFrame(dataset,columns=['datagram','label'])
    dataset = dataset.sample(frac = 1)
    # print(dataset.head())
    write_dataset_tsv(dataset['datagram'], dataset['label'], path, new_file_prefix)