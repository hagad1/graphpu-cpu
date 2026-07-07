import os
from datetime import datetime
import numpy as np


def save_result(dataset_name, content, results_dir_name="results"):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(project_dir)
    results_dir = os.path.join(base_dir, results_dir_name)

    os.makedirs(results_dir, exist_ok=True)
    dataset_dir = os.path.join(results_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%m-%d_%H_%M")
    filename = f"{dataset_name}_{timestamp}.txt"
    file_path = os.path.join(dataset_dir, filename)

    with open(file_path, "w") as f:
        f.write(content)

    print(f"Result saved to: {file_path}")


def write_results_to_file(data, dataset_name, seeds, final_results, params, num_obs_p, results_dir_name):
    content = f'Dataset: {data.dataset_name}, Seeds: {seeds}\n\n'
    f1_means_stds = ''
    acc_means_stds = ''
    acc_p_means_stds = ''
    time_means_stds = ''

    for model, results in final_results.items():
        acc = [result.acc for result in results]
        f1 = [result.f1 for result in results]
        acc_p = [result.correct_p_obs for result in results]
        time = [result.runtime for result in results]
        content += f'{model}:\n'
        content += f'F1: {f1}\n'
        content += f'F1 (MEAN,STD): ({round(np.mean(f1), 5)},{round(np.std(f1), 5)})\n'
        content += f'ACC: {acc}\n'
        content += f'ACC (MEAN,STD): ({round(np.mean(acc), 5)},{round(np.std(acc), 5)})\n'
        content += f'ACC_P: {acc_p}\n'
        content += f'ACC_P (MEAN,STD): ({round(np.mean(acc_p), 5)},{round(np.std(acc_p), 5)})\n'
        content += f'TIME: {time}\n'
        content += f'TIME (MEAN,STD): ({round(np.mean(time), 5)},{round(np.std(time), 5)})\n'
        content += '\n\n'

        f1_means_stds += f'F1 MEAN_STD ({model}):  ${round(np.mean(f1), 1)}_{{\\pm{round(np.std(f1), 1)}}}$\n'
        acc_means_stds += f'ACC MEAN_STD ({model}):  ${round(np.mean(acc), 1)}_{{\\pm{round(np.std(acc), 1)}}}$\n'
        acc_p_means_stds += f'ACC_P MEAN_STD ({model}):  ${round((np.mean(acc_p) / num_obs_p) * 100, 1)}_{{\\pm{round((np.std(acc_p) / num_obs_p) * 100, 1)}}}$\n'
        time_means_stds += f'TIME MEAN_STD ({model}):  ${round(np.mean(time), 1)}_{{\\pm{round(np.std(time), 1)}}}$\n'

    content += f1_means_stds
    content += '\n'
    content += acc_means_stds
    content += '\n'
    content += acc_p_means_stds
    content += '\n'
    content += time_means_stds
    content += '\n\n'
    dict_content = "\n".join([f"{key} - {value}" for key, value in params.items()])
    content += dict_content
    results_dir_name = "results" if results_dir_name is None else results_dir_name
    save_result(dataset_name=dataset_name, content=content, results_dir_name=results_dir_name)