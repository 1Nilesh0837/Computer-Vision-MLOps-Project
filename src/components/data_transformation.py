import sys
from pathlib import Path
import pandas as pd
import seaborn as sns
from src.utils import (draw_and_save_seaborn_plot, get_param_config_yaml,
                       stratified_group_train_test_split)
from src.logger import logging
from src.exception import CustomException

# Set reproducibility
SEED = 0

class DataTransformation:
    def __init__(self, project_path: Path):
        self.project_path = project_path
        self.param_config = get_param_config_yaml(self.project_path)
        self.img_data_paths = self.param_config['image_data_paths']

    def expand_img_df_with_average_values_from_another_img_df(self, df1, df2,
                                                              selected_images,
                                                              df2_columns_to_calculate_averages,
                                                              df1_image_name_column,
                                                              df2_image_name_column,
                                                              df2_columns_to_rename_in_new_df):
        """Expand a pd.DataFrame with selected images with columns from another pd.DataFrame
        with averages calculated for each group of these images.
        """
        try:
            rename_columns = {df2_image_name_column: df1_image_name_column}

            if df2_columns_to_rename_in_new_df:
                rename_columns.update({col: 'avg_' + col for col in df2_columns_to_rename_in_new_df})

            avg_df = (df2.loc[df2[df2_image_name_column].isin(selected_images),
                              df2_columns_to_calculate_averages + [df2_image_name_column]]
                         .groupby(df2_image_name_column)
                         .agg('mean')
                         .round()
                         .reset_index()
                         .rename(columns=rename_columns))

            new_expanded_df = (df1.loc[df1[df1_image_name_column].isin(selected_images)]
                                  .merge(avg_df, on=df1_image_name_column, how='left'))
            return new_expanded_df
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, save_eda_plots=False):
        logging.info("Entered the initiate_data_transformation method of DataTransformation class")
        try:
            # Split data into training and test sets
            img_info_df, img_bbox_df = [
                pd.read_csv(self.project_path / self.img_data_paths[csv_data_file])
                for csv_data_file in ['info_csv_file', 'bboxes_csv_file']]
            
            train_ids, test_ids = stratified_group_train_test_split(img_info_df['Name'],
                                                                    img_info_df['Number_HSparrows'],
                                                                    img_info_df['Author'],
                                                                    SEED)
            
            # The training set must be larger than the test one
            if train_ids.size < test_ids.size:
                train_ids, test_ids = test_ids, train_ids

            # Create and save training and test CSV files
            train_test_dfs = []
            for ids, fpath in zip((train_ids, test_ids), ('train_csv_file', 'test_csv_file')):
                fpath = self.project_path / self.img_data_paths[fpath]
                fpath.parent.mkdir(exist_ok=True, parents=True)

                sel_imgs = img_info_df.Name.iloc[ids]
                cols_to_calculate_avg = ['bbox_width', 'bbox_height', 'image_width', 'image_height']
                expanded_df = self.expand_img_df_with_average_values_from_another_img_df(
                    img_info_df, img_bbox_df, sel_imgs, cols_to_calculate_avg,
                    'Name', 'image_name', cols_to_calculate_avg[:2])
                train_test_dfs.append(expanded_df)
                expanded_df.to_csv(fpath, index=False)
                logging.info(f"Saved dataset to {fpath}")

            # EDA plots logic (simplified for the component)
            if save_eda_plots:
                # ... EDA plotting logic could be here if needed ...
                logging.info("EDA plots generation requested (skipping implementation details for brevity)")
                pass

            return train_test_dfs

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == '__main__':
    try:
        project_path = Path.cwd()
        obj = DataTransformation(project_path)
        obj.initiate_data_transformation(save_eda_plots=True)
    except Exception as e:
        raise CustomException(e, sys)
