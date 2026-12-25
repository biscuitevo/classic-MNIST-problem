class Image:
    def __init__(self):
        self.p = [[0.0] * 28 for _ in range(28)]
        self.num = -1

def LoadTrainDataset():
    train_images = r"data\train-images.idx3-ubyte"
    train_labels = r"data\train-labels.idx1-ubyte"
    
    train_dataset = [  ]
    
    with open(train_images, "rb") as f: #read train images
        f.read(2) #zeros
        f.read(1) #08 - means 8u_int
        f.read(1) #03 - means 3 demensions (cnt < line < vector > >)
        train_images_cnt = int( (f.read(4)).hex(), 16 ) #cnt of images = 60000
        train_images_height = int( (f.read(4)).hex(), 16 ) #images height = 28
        train_images_width = int( (f.read(4)).hex(), 16 ) #images wigth = 28
        for z in range(train_images_cnt):
            #if (z%6000 == 0):
            #    print("10%")
            current_image = Image()
            for y in range(train_images_height):
                for x in range(train_images_width):
                    current_image.p[y][x] = (int( (f.read(1)).hex(), 16 ) / 255.0)
            train_dataset.append(current_image)
        
    with open(train_labels, "rb") as f: #read train labels
        f.read(2) #zeros
        f.read(1) #08 - means 8u_int
        f.read(1) #01 - means 1 demensions
        train_labels_cnt = int( (f.read(4)).hex(), 16 ) #cnt of labels = 60000
        for z in range(train_labels_cnt):
            train_dataset[z].num = (int( (f.read(1)).hex(), 16 ))
    
    return train_dataset


def LoadTestDataset():
    test_images = r"data\t10k-images.idx3-ubyte"
    test_labels = r"data\t10k-labels.idx1-ubyte"
    
    test_dataset = [  ]

    with open(test_images, "rb") as f: #read test images
        f.read(2) #zeros
        f.read(1) #08 - means 8u_int
        f.read(1) #03 - means 3 demensions (cnt < line < vector > >)
        test_images_cnt = int( (f.read(4)).hex(), 16 ) #cnt of images = 10000
        test_images_height = int( (f.read(4)).hex(), 16 ) #images height = 28
        test_images_width = int( (f.read(4)).hex(), 16 ) #images wigth = 28
        for z in range(test_images_cnt):
            #if (z%1000 == 0):
            #    print("10%")
            current_image = Image()
            for y in range(test_images_height):
                for x in range(test_images_width):
                    current_image.p[y][x] = (int( (f.read(1)).hex(), 16 ) / 255.0)
            test_dataset.append(current_image)
        
    with open(test_labels, "rb") as f: #read train labels
        f.read(2) #zeros
        f.read(1) #08 - means 8u_int
        f.read(1) #01 - means 1 demensions
        test_labels_cnt = int( (f.read(4)).hex(), 16 ) #cnt of labels = 10000
        for z in range(test_labels_cnt):
            test_dataset[z].num = (int( (f.read(1)).hex(), 16 ))
            
    return test_dataset
                



