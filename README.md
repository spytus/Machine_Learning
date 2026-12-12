# Cabin airflow CNN surrogate

CFD data from OpenFOAM (buoyantFoam) is used to train a U-Net that predicts the velocity field (u, v, w) on XY cut-planes of a car cabin.

## Files

- `cabin_buoyantFoam1/2/3` - OpenFOAM case templates (three geometry variants)
- `Allrun` - runs the full parameter sweep (729 cases)
- `SDF_Calculations.ipynb` - builds the HDF5 datasets from the CFD results
- `U_Net_Training.py` - training
- `U_Net_Validation.py` - validation against CFD
- `U_Net_Testing.py` - prediction on new cases

## Requirements

- OpenFOAM v10 and MPI (cases run on 8 processors)
- Python with TensorFlow/Keras, numpy, scipy, h5py, pandas, matplotlib, Jupyter
- ffmpeg (for the animations)
- A GPU for training

## 1. Create a test case

1. Pick a case folder, e.g. `cabin_buoyantFoam1`.
2. Edit the geometry in `system/snappyHexMeshDict` and the inlet/outlet/window boxes in `system/topoSetDict` if needed.
3. Set the cut-planes to be written in `system/cutPlanes`.
4. Run `./Allrun` to test a single case (blockMesh, snappyHexMesh, topoSet, createPatch, buoyantFoam).
5. Open `view.foam` in ParaView and check the mesh, patches and that the solution has converged.

## 2. Launch all cases

1. Copy the sweep `Allrun` into the case folder.
2. Check the parameter lists at the top of the script: inlet velocity, inlet position, inlet temperature, ambient temperature, floor temperature and roof heat flux (3 values each, 3^6 = 729 cases).
3. Run it in the background: `nohup ./Allrun > sweep.log 2>&1 &`
4. Each case ends up in its own `case_<N>` folder with the logs, params and cut-plane data.

## 3. Extract the dataset

1. Open `SDF_Calculations.ipynb` and set `project_path` to the folder with the `case_<N>` folders.
2. Read the plane files of every case and save them as `Combined_Planes.h5`.
3. Split into input and output channels (outputs are p, T, u, v, w).
4. Add the case parameters as extra input channels and scale them.
5. Combine everything into `All_Input_Channels.h5` and `All_Output_Channels.h5`.

## 4. Train the model

1. Open `U_Net_Training.py` and set the dataset paths.
2. Scale the data, sort the points onto a grid and downsample the planes from 61x61 to 31x31.
3. Shuffle and split 96% train / 4% test.
4. Build the U-Net and train it (MAE loss, Adam, batch size 2048, 150 random folds of 7000 samples).
5. Create the checkpoint folders first: `mkdir -p Run_03_11_Sim_All_31_31/val_mae Run_03_11_Sim_All_31_31/mae`
6. Pick the checkpoint with the lowest `val_mae`.

## 5. Validate

1. Open `U_Net_Validation.py` and load the chosen weights.
2. Predict on the test cases.
3. Upsample back to 61x61, restore the original point order and undo the scaling.
4. Compare CFD and DNN with the contour plots, line plots and animations the script saves.

## 6. Predict new cases

1. Prepare `Test_Input_Channels` the same way as the training inputs.
2. Open `U_Net_Testing.py`, set the input path and the weights path.
3. Run it to get the predicted u, v, w plots and animations. There is no CFD reference here, so nothing is compared.
