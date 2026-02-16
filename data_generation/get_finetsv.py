import os
import json
from finetuning_data_jsongen import (
    dataset_extract,
    enhance_based_tsv
)
import re

output = "output_flow"
fine_data = "fine_data_flow"

def convert_path(old_path, new_base, dataset_name):
    relative_path = old_path.split(dataset_name, 1)[1] #'/video/flow_video_180s1080p_05_split_00023_20190301174107/video_180s1080p_05_split_00023_20190301174107.pcap.TCP_130-206-193-108_443_192-168-1-149_41352.pcap'
    name = dataset_name.split("_")[0] 
    _, category, trace, flow = relative_path.split("/", 3) #video flow_video_180s1080p_05_split_00023_20190301174107   video_180s1080p_05_split_00023_20190301174107.pcap.TCP_130-206-193-108_443_192-168-1-149_41352.pcap
    trace = trace.split("_no_retransmission")[0]    # flow_video_x1_05
    flow = trace.split("flow_")[1] + ".pcap" + flow.split(".pcap")[1] + ".pcap"  # 'video_x1_05.pcap.TCP_72-150-88-126_443_192-168-1-80_40322'

    relative_path = os.path.join(category, trace, flow)  #video/flow_video_180s1080p_05_split_00023_20190301174107/flow_video_180s1080p_05_split_00023_20190301174107.pcap.TCP_130-206-193-108_443_192-168-1-149_41352.pcap
    # 构造新的路径
    new_path = os.path.join(new_base, name + "/" + relative_path) #'../../CICFlowMeter-4.0/output/uav_5s/video/flow_video_180s1080p_05_split_00023_20190301174107/video_180s1080p_05_split_00023_20190301174107.pcap.TCP_130-206-193-108_443_192-168-1-149_41352.pcap'
    
    return new_path
def read_feature_csv(file_path, dataset_name):
    pcap_path = convert_path(file_path, f"../../dataPcap_feature", dataset_name) #'../../dataPcap_feature/uav/video/flow_video_x1_05/video_x1_05.pcap.TCP_72-150-88-126_443_192-168-1-80_40322.pcap'
    csv_path = convert_path(file_path, f"../../CICFlowMeter-4.0/{output}", dataset_name) + "_Flow.csv" #'../../CICFlowMeter-4.0/output/uav/video/flow_video_x1_05/video_x1_05.pcap.TCP_72-150-88-126_443_192-168-1-80_40322.pcap_Flow.csv'
    feature = list()
    if re.search(r"_0{4}\d_", csv_path):
        csv_path = re.split(r'_0{4}\d_', csv_path, maxsplit=1)[0] + ".pcap_Flow.csv"  #去掉_00000_后缀
    if not os.path.exists(csv_path):
        csv_path_new = convert_path(file_path, f"../{output}", dataset_name) + "_Flow.csv"       #'../output/uav/video/flow_video_x1_05/video_x1_05.pcap.TCP_72-150-88-126_443_192-168-1-80_40322.pcap_Flow.csv'
        pcap_path_dir = os.path.dirname(pcap_path)   # '../../dataPcap_feature/uav/video/flow_video_x1_05'
        csv_path_new_dir = os.path.dirname(csv_path_new)    #'../output_flow/uav/video/flow_video_x1_05'
        cmd = f"bash get_flow_csv.sh {pcap_path} {csv_path_new_dir}"
        os.system(cmd)
    try:
        with open(csv_path, 'r') as f:
            for line_id, line in enumerate(f):
                if line_id == 0:
                    continue
                if line_id == 1:
                    line = line[:-1].split(",")
                    for i in range(len(line)):
                        if i not in [0, 1, 2, 3, 4, 6, 83]:
                            feature.append(line[i])
                    break       #仅保留第一行特征
    except Exception as e:
        print(f"Error reading file {csv_path}: {e}")
        return []

    # print(feature)
    return feature

#由data.json生成tsv文件
def get_json(name, et=False, enhance=1):
    dataset_name = name #uav_5s
    
    feature_root = f"../../CICFlowMeter-4.0/{output}"       #'../../CICFlowMeter-4.0/output'
    
    dateset_root = "../../dataPcap_flow_/" + dataset_name #数据集路径     #../../dataPcap/uav_5s
    dateset_path = dateset_root + "/" + dataset_name + f"_data_enhance{enhance}.json"   #原始json文件 '../../dataPcap/uav_5s/uav_5s_data.json'
    dataset_save_path = f"./{fine_data}/" + dataset_name + f"_enhance{enhance}"     # 数据集保存路径  './fine_data/uav_5s'
    if not et:
        dataset_save_file = dataset_save_path + "/data.json"    #  './fine_data/uav_5s/data.json'
    else:
        dataset_save_file = dataset_save_path + "/et_data.json"    #  './fine_data/uav_5s/data.json'
    if os.path.exists(dataset_save_file):
        print("*******JSON file already exists, skipping generation.")
        return
    if not os.path.exists(dataset_save_path):
        os.makedirs(dataset_save_path)
    fine_json = dict()
    with open(dateset_path,'r') as json_file:
        content = json.load(json_file)
        label_to_idx = dict()
        for i, label in enumerate(content.keys()):  # 0 malware
            label_to_idx[label] = i
            fine_json[str(i)] = dict()
            fine_json[str(i)]["samples"] = 0
            fine_json[str(i)]["datagram"] = dict()
            fine_json[str(i)]["feature"] = dict()

        for label, traces in content.items():   #malware
            for trace_name, trace in traces.items(): #flow_666_anon_split_00012_20200728172912
                for flow_name, flow in trace.items():   #flow_name: pcap包名_enhance_0    dateset_root+"/"+label+"/"+trace_name+"/"+flow_name[:-10]：数据流层次pcap路径
                    feature = read_feature_csv(dateset_root+"/"+label+"/"+trace_name+"/"+flow_name[:-10], dataset_name)
                    flow_payload = ''
                    packet_count = 0
                    for _, packet in flow.items():
                        if not et:
                            flow_payload += '[SEP] '
                            payload = packet[1][:320]
                        else:
                            payload = packet[1][240:]
                        flow_payload += payload
                        packet_count += 1
                        if packet_count == 5:
                            break
                    # if packet_count <= 2:   #排除小包
                    #     continue
                    fine_json[str(label_to_idx[label])]["samples"] += 1
                    fine_json[str(label_to_idx[label])]["datagram"][str(fine_json[str(label_to_idx[label])]["samples"])] = flow_payload
                    fine_json[str(label_to_idx[label])]["feature"][str(fine_json[str(label_to_idx[label])]["samples"])] = feature
    json_file.close()
    with open(dataset_save_file, "w") as f:
        json.dump(fine_json, f, indent=4)
    

def get_tsv(name,et=False,random_seed=None, enhance=1):
    # 设置路径
    dataset_name = name
    train_rate = 0.8
    samples = 500
    enhance_factor = 1
    dataset_save_path = f"./{fine_data}/" + dataset_name + f"_enhance{enhance}"   # 数据集保存路径
    if not os.path.exists(dataset_save_path):
        os.makedirs(dataset_save_path)
    print("Converting to TSV format...")
    features = ["datagram", "feature"]
    dataset_extract(
        dataset_save_path=dataset_save_path,
        features=features,
        train_rate=train_rate,
        samples=samples,
        et=et,
        random_seed=random_seed
    )       
    print("Performing data augmentation...")
    if not et:
        enhance_based_tsv(
            path=dataset_save_path + "/" + str(train_rate) + "/",
            filename="train_"+str(samples)+"_dataset.tsv",
            new_file_prefix="train_enhanced"+str(samples)+"_"+str(enhance_factor),
            enhance_factor=enhance_factor  # 增强倍数
        )


def main(name, et=False, random_seed=None,enhance=1):
    get_json(name, et,enhance)
    get_tsv(name,et,random_seed,enhance)


if __name__ == "__main__":

    file_list = ['cic-iot_300s', 'andro_300s', 'idi', 'isd_30_1s', 'service', 'uav_5s', 'ustcMal', 'ustc', 'app', 'tor']     #running crossterm mutilhead
    enhances = [1, 1, 2, 1, 1, 1, 1, 1, 1, 1]
    random_seeds = [1, 2, 3, 4]
    for i in range(len(file_list)):
        file = file_list[i]
        enhance = enhances[i]
        print(f"Processing dataset: {file} with enhance factor: {enhance}")
        for random_seed in random_seeds:
            for et in [False, True]:
                main(file, et=et, random_seed=random_seed, enhance=enhance)
