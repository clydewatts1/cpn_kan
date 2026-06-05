
# read in file 
# get current directory
import os
# get directory of python script
current_dir = os.path.dirname(os.path.abspath(__file__))
file=f"{current_dir}/f3_quadratic_zero_10.template"
batch_sizes=[1, 2, 5, 10, 25, 50, 100,150,200,250,300,350,400,500,600,700,800,1000]
for i in batch_sizes:
    output_file=f"{current_dir}/f3_quadratic_zero_{i}.yaml"
    with open(file, "r") as f:
        lines = f.readlines()
    with open(output_file, "w") as f:
        for line in lines:
            line = line.replace("BATCH_SIZE", str(i))
            f.write(line)
    print(f"Generated {output_file}")
    
    