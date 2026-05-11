import os
import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils import get_param_config_yaml
from src.logger import logging
from src.exception import CustomException

class DataIngestion:
    def __init__(self, project_path: Path):
        self.project_path = project_path
        self.param_config = get_param_config_yaml(self.project_path)
        self.img_data_paths = self.param_config['image_data_paths']
        self.new_img_data_paths = self.param_config['new_image_data_paths']

    def update_dir_or_csv_files(self, source, destination):
        """Update only a directory or CSV files, skipping all others."""
        try:
            if source.is_dir() and destination.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            elif (source.suffix == '.csv') and (destination.suffix == '.csv'):
                updated_df = pd.concat([pd.read_csv(fpath) for fpath in [source, destination]])
                updated_df.to_csv(destination, index=False)
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_ingestion(self):
        logging.info("Entered the initiate_data_ingestion method of DataIngestion class")
        try:
            # Check if new data exist
            new_data_exist = np.all([self.project_path.joinpath(self.new_img_data_paths[fpath]).exists()
                                     for fpath in self.new_img_data_paths])

            # Update raw data
            if new_data_exist:
                for path in self.new_img_data_paths:
                    data_path, new_data_path = [self.project_path / fpath[path]
                                                for fpath in [self.img_data_paths, self.new_img_data_paths]]
                    self.update_dir_or_csv_files(new_data_path, data_path)

                logging.info("Raw data are updated.")
            else:
                logging.info("No new data found to update.")

            return self.img_data_paths

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == '__main__':
    try:
        project_path = Path.cwd()
        obj = DataIngestion(project_path)
        obj.initiate_data_ingestion()
    except Exception as e:
        raise CustomException(e, sys)
