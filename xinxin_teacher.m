close all
clear all
clc
tic
% load("database for comparing with TLmethod");
% data= rand_smaple_supervise(yeast,0.2);
load('database for comparing with TLmethod');

data=iris;
% data(:,2)=[];  %fate数据集需要打�?
% data(:,10)=[];
[sample_number,property_number] = size(data);
property_number = property_number-1;

for i=1:property_number
    tempmin = min(data(:,i));
    tempmax = max(data(:,i));
    data(:,i) = (data(:,i)-tempmin)/(tempmax-tempmin);
end

class = data(:,end);
property = data(:,1:property_number);
class_name = unique(class);
class_number = length(class_name);
class_index_cell = cell(class_number,1);
property_cell = cell(class_number,1);
class_se = 1:class_number;
for i = 1:class_number
    class_index_cell{i} = find(class == class_name(i));
    property_cell{i} = property(class_index_cell{i},:);
end

% % v=zeros(1,property_number);

lambda = 1*ones(1,2);
lambda = [2,1];
Maxepoches = 100;

lr = 0.2;

up_boundary_weight = 0.7;

distances = zeros(sample_number,sample_number,property_number);
relation = zeros(sample_number,sample_number,property_number);
for i = 1:sample_number
    temp = sqrt((repmat(property(i,:),[sample_number,1])-property).^2);
    uptemp = 1-temp;
    for j = 1:property_number
        distances(i,:,j) = temp(:,j)';
        relation(i,:,j) = uptemp(:,j)';
    end
end
lowapprox = zeros(sample_number,class_number,property_number);
upapprox = zeros(sample_number,class_number,property_number);
D = zeros(sample_number,class_number);
for i = 1:sample_number
    wawa = find(class_name == class(i));
    D(i,wawa) = 1;
end
haha = zeros(sample_number,class_number,property_number);
for j = 1:property_number
    for i = 1:sample_number
        for k=1:class_number
            haha1 = min(D(:,k)',relation(i,:,j));
            haha2 = sum(haha1)/sum(relation(i,:,j));
            haha(i,k,j) = haha2;
        end
    end
end
for j = 1:property_number
    for i = 1:sample_number
        for k=1:class_number
            wahaha1 = min(max(haha(:,k,j)',distances(i,:,j)));
            lowapprox(i,k,j) = wahaha1;
            wahaha2 = max(min(haha(:,k,j)',relation(i,:,j)));
            upapprox(i,k,j)= wahaha2;
        end
    end
end

% for i=1:property_number
%     for j=1:class_number
%         temp=class_se;
%         temp(j)=[];
%         lowapprox(:,j,i)=min(distances(:,cell2mat(class_index_cell(temp)),i),[],2);
%         upapprox(:,j,i)=max(relation(:,class_index_cell{j},i),[],2);
%     end
% end

F = zeros(sample_number,property_number);
for i = 1:property_number
    [~,index] = max(lowapprox(:,:,i),[],2);
    for j = 1:sample_number
        if class_name(index(j)) == class(j)
            F(j,i)=1;
        end
    end
end
v = 10^(-2)*sum(F,1);

boundarydomain = upapprox-lowapprox;
Z = zeros(property_number,property_number);
for j = 1:class_number
    tempmat =  squeeze(boundarydomain(:,j,:));
    Z = Z+tempmat'*tempmat;
end
for k = 1:Maxepoches
    temp = exp(v);
    w = temp/sum(temp);
    boundary = zeros(sample_number,class_number);
%     FBN=zeros(sample_number,class_number);
    for i = 1:property_number
%         FBN=FBN+w(i)*(1-boundarydomain(:,:,i));
          boundary = boundary+w(i)*boundarydomain(:,:,i);
    end
    
    rho = F*w';
%     WBN=ones(sample_number,class_number)-FBN;
    
    Tsse = (1/2)* sum(sum(boundary.^2))+(lambda(1)/2)*sum((ones(sample_number,1)-rho).^2)+(lambda(2)/2)*sum(w.^2)
    error(k) = Tsse;
    matdiff = (diag(w)-w'*w);
    tidu1 = 2*matdiff*Z*w';
    tidu2 = 2*matdiff*(F'*F*w'-F'*ones(sample_number,1));
%     tidu3=2*w'.*(w'.*(sum(w)-w')/(sum(w)^2));
    tidu3 = 2*matdiff*w';
    globaltidu = (1/2)*tidu1+(lambda(1)/2)*tidu2+(lambda(2)/2)*tidu3;
    
    v = v'-lr*globaltidu;
    v = v';
end
w = exp(v)/sum(exp(v));
% plot(1:Maxepoches,error)
[new_w,index] = sort(w,2,'descend');
temp = 0;
for i = 1:property_number
    temp = temp+new_w(i);
    if temp>=up_boundary_weight
        break
    end
end
property_subset_index = index(1:i);
toc
disp(toc)

delta = 0.5;

N = 10;         %设置交叉验证的份�?
rawrand = randperm(size(data,1));
randdata = data(rawrand,:);
divnum = fix(sample_number/N);
lastdivnum = sample_number-(N-1)*divnum;
divma = divnum*ones(1,N);
divma(N) = lastdivnum;
cell_data = mat2cell(randdata,divma);
r = [];
r1 = [];
r2 = [];
r3 = [];
r4 = [];


for n = 1:N
    time1 = cputime;
    cell_data = circshift(cell_data,1);
    tran_data = cell2mat(cell_data(1:N-1));
    test_data = cell_data{N};
    tran_property_data = tran_data(:,1:property_number);
    tran_class_data = tran_data(:,end);
    test_property_data = test_data(:,1:property_number);
    test_class_data = test_data(:,end);
    
%     tranpropertydata = cell(1,class_number);
%     cmd = '-c 100  -t 3';
%     model = libsvmtrain(tran_class_data,tran_property_data,cmd);
%     [predict_label, test_accuracy,dec_values] = libsvmpredict(test_class_data,test_property_data, model);
%     r1 = [r1,test_accuracy(1)/100];
%     cmd = '-c 100  -t 3';
%     model = libsvmtrain(tran_class_data,tran_property_data(:,property_subset_index),cmd);
%     [predict_label, test_accuracy,dec_values] = libsvmpredict(test_class_data,test_property_data(:,property_subset_index), model);
%     r2 = [r2,test_accuracy(1)/100];

    %KNN算法，这里要自己修改K�?
    test_accuracy = KNNO(tran_property_data,tran_class_data,test_property_data,test_class_data,3);
    r3 = [r3,test_accuracy];
    test_accuracy = KNNO(tran_property_data(:,property_subset_index),tran_class_data,test_property_data(:,property_subset_index),test_class_data,3);
    r4 = [r4,test_accuracy];
    time2 = cputime;
    time(1,n) = (time2-time1);
end
r = [r3;r4];
mean_r = sum(r,2)./size(r,2);
temp = (r-mean_r).^2;
E = sqrt(sum(temp,2)/size(r,2));
mean_t = sum(time)/10;
mean_t1 = (time-mean_t).^2;
e = sqrt(sum(mean_t1)/10);
disp(r)
disp(mean_r)
disp(E)
disp(property_subset_index)
disp(e)
