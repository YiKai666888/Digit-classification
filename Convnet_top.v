`include "/home/lab911_1/Desktop/7113064509/NTHU/Digit_classification/sim/sram_model/sram_36x192b.v"
`include "/home/lab911_1/Desktop/7113064509/NTHU/Digit_classification/sim/sram_model/sram_640x72b.v"
`include "/home/lab911_1/Desktop/7113064509/NTHU/Digit_classification/sim/sram_model/sram_64x8b.v"
module Convnet_top #(
           parameter CH_NUM = 4,
           parameter ACT_PER_ADDR = 4,
           parameter BW_PER_ACT = 12,
           parameter WEIGHT_PER_ADDR = 9,
           parameter BIAS_PER_ADDR = 1,
           parameter BW_PER_PARAM = 8
       )
       ( clk, rst_n, enable, busy, valid, input_data,
         sram_rdata_a0, sram_rdata_a1, sram_rdata_a2, sram_rdata_a3,
         sram_rdata_b0, sram_rdata_b1, sram_rdata_b2, sram_rdata_b3,
         sram_rdata_weight, sram_rdata_bias,
         sram_raddr_a0, sram_raddr_a1, sram_raddr_a2, sram_raddr_a3,
         sram_raddr_b0, sram_raddr_b1, sram_raddr_b2, sram_raddr_b3,
         sram_raddr_weight, sram_raddr_bias,
         sram_wen_a0, sram_wen_a1, sram_wen_a2, sram_wen_a3,
         sram_wen_b0, sram_wen_b1, sram_wen_b2, sram_wen_b3,
         sram_wordmask_a, sram_wordmask_b, sram_waddr_a, sram_waddr_b, sram_wdata_a, sram_wdata_b);
input clk;
input rst_n; //(active low)
input enable; // start sending image from testbanch
output reg busy; // control signal for stopping loading input image
output reg valid; // output valid for testbench to check answers in corresponding SRAM groups
input [BW_PER_ACT - 1:0] input_data; // input image data
// read data from SRAM group A
input [CH_NUM * ACT_PER_ADDR * BW_PER_ACT - 1:0] sram_rdata_a0, sram_rdata_a1, sram_rdata_a2, sram_rdata_a3;
// read data from SRAM group B
input [CH_NUM * ACT_PER_ADDR * BW_PER_ACT - 1:0] sram_rdata_b0, sram_rdata_b1, sram_rdata_b2, sram_rdata_b3;
// read data from parameter SRAM
input [WEIGHT_PER_ADDR * BW_PER_PARAM - 1:0] sram_rdata_weight;
input [BIAS_PER_ADDR * BW_PER_PARAM - 1:0] sram_rdata_bias;
// read address to SRAM group A
output reg [5:0] sram_raddr_a0, sram_raddr_a1, sram_raddr_a2, sram_raddr_a3;
// read address to SRAM group B
output reg [5:0] sram_raddr_b0, sram_raddr_b1, sram_raddr_b2, sram_raddr_b3;
// read address to parameter SRAM
output reg [9:0] sram_raddr_weight;
output reg [5:0] sram_raddr_bias;

// write enable for SRAM groups A & B
output reg sram_wen_a0 , sram_wen_a1, sram_wen_a2, sram_wen_a3, sram_wen_b0, sram_wen_b1, sram_wen_b2, sram_wen_b3;
// word mask for SRAM groups A & B
output reg [CH_NUM * ACT_PER_ADDR - 1:0] sram_wordmask_a, sram_wordmask_b;
// write addrress to SRAM groups A & B
output reg [5:0] sram_waddr_a, sram_waddr_b;
// write data to SRAM groups A & B
output reg [CH_NUM * ACT_PER_ADDR * BW_PER_ACT - 1:0] sram_wdata_a, sram_wdata_b;

parameter [2:0] unshuffle = 3'd0, read_weight = 3'd1 ,conv1 = 3'd2 , conv2 = 3'd3, conv3 = 3'd4, pooling = 3'd5;
reg [15:0] wordmask_a;
reg [2:0] state,next_state;
reg [9:0] data_counter;   //計算第幾筆資料
reg [4:0] cycle_counter,cycle_counter_o,cycle_counter_c;    //計算address用
wire [4:0] cycle_counter_sub4,cycle_counter_c_double,cycle_counter_double;
reg[5:0] addr_counter,addr_control,flag_counter; //計算address用
reg [1:0] weight_counter;
wire flag;
reg wen_flag_horizontal,wen_flag_vertical,flag_r,flag2_r;
reg [11:0] test,input_buffer;
wire signed [7:0] ker0_ch0,ker1_ch0,ker2_ch0,ker3_ch0,ker4_ch0,ker5_ch0,ker6_ch0,ker7_ch0,ker8_ch0;
wire signed [7:0] ker0_ch1,ker1_ch1,ker2_ch1,ker3_ch1,ker4_ch1,ker5_ch1,ker6_ch1,ker7_ch1,ker8_ch1;
wire signed [7:0] ker0_ch2,ker1_ch2,ker2_ch2,ker3_ch2,ker4_ch2,ker5_ch2,ker6_ch2,ker7_ch2,ker8_ch2;
wire signed [7:0] ker0_ch3,ker1_ch3,ker2_ch3,ker3_ch3,ker4_ch3,ker5_ch3,ker6_ch3,ker7_ch3,ker8_ch3;
reg signed [11:0] feature_map_0_ch0,feature_map_1_ch0,feature_map_2_ch0,feature_map_3_ch0,feature_map_4_ch0,feature_map_5_ch0,feature_map_6_ch0,feature_map_7_ch0,feature_map_8_ch0;
reg signed [11:0] feature_map_0_ch1,feature_map_1_ch1,feature_map_2_ch1,feature_map_3_ch1,feature_map_4_ch1,feature_map_5_ch1,feature_map_6_ch1,feature_map_7_ch1,feature_map_8_ch1;
reg signed [11:0] feature_map_0_ch2,feature_map_1_ch2,feature_map_2_ch2,feature_map_3_ch2,feature_map_4_ch2,feature_map_5_ch2,feature_map_6_ch2,feature_map_7_ch2,feature_map_8_ch2;
reg signed [11:0] feature_map_0_ch3,feature_map_1_ch3,feature_map_2_ch3,feature_map_3_ch3,feature_map_4_ch3,feature_map_5_ch3,feature_map_6_ch3,feature_map_7_ch3,feature_map_8_ch3;
wire signed [19:0] mul0_ch0,mul1_ch0,mul2_ch0,mul3_ch0,mul4_ch0,mul5_ch0,mul6_ch0,mul7_ch0,mul8_ch0;
wire signed [19:0] mul0_ch1,mul1_ch1,mul2_ch1,mul3_ch1,mul4_ch1,mul5_ch1,mul6_ch1,mul7_ch1,mul8_ch1;
wire signed [19:0] mul0_ch2,mul1_ch2,mul2_ch2,mul3_ch2,mul4_ch2,mul5_ch2,mul6_ch2,mul7_ch2,mul8_ch2;
wire signed [19:0] mul0_ch3,mul1_ch3,mul2_ch3,mul3_ch3,mul4_ch3,mul5_ch3,mul6_ch3,mul7_ch3,mul8_ch3;
// reg signed [19:0] mul0_ch0_r,mul1_ch0_r,mul2_ch0_r,mul3_ch0_r,mul4_ch0_r,mul5_ch0_r,mul6_ch0_r,mul7_ch0_r,mul8_ch0_r;
// reg signed [19:0] mul0_ch1_r,mul1_ch1_r,mul2_ch1_r,mul3_ch1_r,mul4_ch1_r,mul5_ch1_r,mul6_ch1_r,mul7_ch1_r,mul8_ch1_r;
// reg signed [19:0] mul0_ch2_r,mul1_ch2_r,mul2_ch2_r,mul3_ch2_r,mul4_ch2_r,mul5_ch2_r,mul6_ch2_r,mul7_ch2_r,mul8_ch2_r;
// reg signed [19:0] mul0_ch3_r,mul1_ch3_r,mul2_ch3_r,mul3_ch3_r,mul4_ch3_r,mul5_ch3_r,mul6_ch3_r,mul7_ch3_r,mul8_ch3_r;
// reg signed [20:0] feature_map [0:23] [0:23] ;
wire signed [20:0] mul_result_add_ch0,mul_result_add_ch1,mul_result_add_ch2,mul_result_add_ch3,bias_w;
wire signed [24:0] mul_result_add,relu,quantize;
reg signed [24:0] mul_result_add_bias;
reg signed [11:0] conv1_result;
reg signed [71:0] weight_ch0_r,weight_ch1_r,weight_ch2_r,weight_ch3_r;
reg signed [7:0] bias_r;
wire signed [12:0] q_output;
reg [191:0] a0_r,a1_r,a2_r,a3_r,b0_r,b1_r,b2_r,b3_r;
wire [191:0] memory_select_0,memory_select_1,memory_select_2,memory_select_3;
reg signed [24:0] pooling_reg [0:7][0:7];
reg [24:0] pooling_result;
wire [11:0] pooling_result_12bits;
//buffer//
always @(posedge clk )
begin
    if(!rst_n)
        a0_r <= 192'd0;
    else
        a0_r <= sram_rdata_a0;
end
always @(posedge clk )
begin
    if(!rst_n)
        a1_r <= 192'd0;
    else
        a1_r <= sram_rdata_a1;
end
always @(posedge clk )
begin
    if(!rst_n)
        a2_r <= 192'd0;
    else
        a2_r <= sram_rdata_a2;
end
always @(posedge clk )
begin
    if(!rst_n)
        a3_r <= 192'd0;
    else
        a3_r <= sram_rdata_a3;
end
always @(posedge clk )
begin
    if(!rst_n)
        b0_r <= 192'd0;
    else
        b0_r <= sram_rdata_b0;
end
always @(posedge clk )
begin
    if(!rst_n)
        b1_r <= 192'd0;
    else
        b1_r <= sram_rdata_b1;
end
always @(posedge clk )
begin
    if(!rst_n)
        b2_r <= 192'd0;
    else
        b2_r <= sram_rdata_b2;
end
always @(posedge clk )
begin
    if(!rst_n)
        b3_r <= 192'd0;
    else
        b3_r <= sram_rdata_b3;
end
//======//
//*************sram_wen*************//
always @(posedge clk )
begin
    if(!rst_n)
        wen_flag_horizontal <= 1'd0;
    else if(cycle_counter == 5'd3 || cycle_counter == 5'd7)
        wen_flag_horizontal <= ~wen_flag_horizontal;
    else
        wen_flag_horizontal <= wen_flag_horizontal;
end
always @(posedge clk )
begin
    if(!rst_n)
        wen_flag_vertical <= 1'd1;
    else if(data_counter == 10'd110 || data_counter == 10'd222 || data_counter == 10'd334 || data_counter == 10'd446 || data_counter == 10'd558 || data_counter == 10'd670)
        wen_flag_vertical <= ~wen_flag_vertical;
    else
        wen_flag_vertical <= wen_flag_vertical;
end
wire cycle_counter_less_than_5;
assign cycle_counter_less_than_5 = (cycle_counter < 5'd4);
always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_a0 <= 1'd1;
    else if(wen_flag_vertical && state == unshuffle)
    begin
        if(( 6'd2 >= sram_waddr_a >= 6'd0) || ( 6'd8 >= sram_waddr_a >= 6'd6) || ( 6'd14 >= sram_waddr_a >= 6'd12) || ( 6'd20 >= sram_waddr_a >= 6'd18)   )
        begin
            if(cycle_counter_less_than_5)
                sram_wen_a0 <= 1'd0;
            else
                sram_wen_a0 <= 1'd1;
        end
        else if(sram_waddr_a == 6'd3 || sram_waddr_a == 6'd9 || sram_waddr_a == 6'd15 || sram_waddr_a == 6'd21)
            sram_wen_a0 <= 1'd0;
        else
            sram_wen_a0 <= 1'd1;
    end
    else if(state == conv2)
    begin
        if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd1 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd5 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd9)
        begin
            if(cycle_counter == 5'd4 || cycle_counter == 5'd5 || cycle_counter == 5'd8 || cycle_counter == 5'd9 || cycle_counter == 5'd12 || cycle_counter == 5'd13 )
                sram_wen_a0 <= 1'd0;
            else
                sram_wen_a0 <= 1'd1;
        end
        else
            sram_wen_a0 <= 1'd1;
    end
    else
        sram_wen_a0 <= 1'd1;
end
always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_a1 <= 1'd1;
    else if(wen_flag_vertical && state == unshuffle)
    begin
        if(( 6'd2 >= sram_waddr_a >= 6'd0) || ( 6'd8 >= sram_waddr_a >= 6'd6) || ( 6'd14 >= sram_waddr_a >= 6'd12) || ( 6'd20 >= sram_waddr_a >= 6'd18)   )
        begin
            if(cycle_counter_less_than_5)
                sram_wen_a1 <= 1'd1;
            else
                sram_wen_a1 <= 1'd0;
        end
        else if(sram_waddr_a == 6'd3 || sram_waddr_a == 6'd9 || sram_waddr_a == 6'd15 || sram_waddr_a == 6'd21)
            sram_wen_a1 <= 1'd1;
        else
            sram_wen_a1 <= 1'd1;
    end
    else if(state == conv2)
    begin
        if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd1 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd5 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd9)
        begin
            if(cycle_counter == 5'd6 || cycle_counter == 5'd7 || cycle_counter == 5'd10 || cycle_counter == 5'd11 )
                sram_wen_a1 <= 1'd0;
            else
                sram_wen_a1 <= 1'd1;
        end
        else
            sram_wen_a1 <= 1'd1;
    end
    else
        sram_wen_a1 <= 1'd1;
end
always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_a2 <= 1'd1;
    else if(!wen_flag_vertical && state == unshuffle)
    begin
        if(( 6'd2 >= sram_waddr_a >= 6'd0) || ( 6'd8 >= sram_waddr_a >= 6'd6) || ( 6'd14 >= sram_waddr_a >= 6'd12) || ( 6'd20 >= sram_waddr_a >= 6'd18)   )
        begin
            if(cycle_counter_less_than_5)
                sram_wen_a2 <= 1'd0;
            else
                sram_wen_a2 <= 1'd1;
        end
        else if(sram_waddr_a == 6'd3 || sram_waddr_a == 6'd9 || sram_waddr_a == 6'd15 || sram_waddr_a == 6'd21)
            sram_wen_a2 <= 1'd0;
        else
            sram_wen_a2 <= 1'd1;
    end
    else if(state == conv2)
    begin
        if(cycle_counter_c == 5'd2 || cycle_counter_c == 5'd3 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd7 )
        begin
            if(cycle_counter == 5'd4 || cycle_counter == 5'd5 || cycle_counter == 5'd8 || cycle_counter == 5'd9 || cycle_counter == 5'd12 || cycle_counter == 5'd13 )
                sram_wen_a2 <= 1'd0;
            else
                sram_wen_a2 <= 1'd1;
        end
        else
            sram_wen_a2 <= 1'd1;
    end
    else
        sram_wen_a2 <= 1'd1;
end
always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_a3 <= 1'd1;
    else if(!wen_flag_vertical && state == unshuffle)
    begin
        if(( 6'd2 >= sram_waddr_a >= 6'd0) || ( 6'd8 >= sram_waddr_a >= 6'd6) || ( 6'd14 >= sram_waddr_a >= 6'd12) || ( 6'd20 >= sram_waddr_a >= 6'd18)   )
        begin
            if(cycle_counter_less_than_5)
                sram_wen_a3 <= 1'd1;
            else
                sram_wen_a3 <= 1'd0;
        end
        else if(sram_waddr_a == 6'd3 || sram_waddr_a == 6'd9 || sram_waddr_a == 6'd15 || sram_waddr_a == 6'd21)
            sram_wen_a3 <= 1'd1;
        else
            sram_wen_a3 <= 1'd1;
    end
    else if(state == conv2)
    begin
        if(cycle_counter_c == 5'd2 || cycle_counter_c == 5'd3 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd7 )
        begin
            if(cycle_counter == 5'd6 || cycle_counter == 5'd7 || cycle_counter == 5'd10 || cycle_counter == 5'd11 )
                sram_wen_a3 <= 1'd0;
            else
                sram_wen_a3 <= 1'd1;
        end
        else
            sram_wen_a3 <= 1'd1;
    end
    else
        sram_wen_a3 <= 1'd1;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_b0 <= 1'd1;
    else if(state == conv1)
    begin
        if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd1 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd5 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd9)
        begin
            if(cycle_counter == 5'd4 || cycle_counter == 5'd5 || cycle_counter == 5'd8 || cycle_counter == 5'd9 || cycle_counter == 5'd12 || cycle_counter == 5'd13 )
                sram_wen_b0 <= 1'd0;
            else
                sram_wen_b0 <= 1'd1;
        end
        else
            sram_wen_b0 <= 1'd1;
    end
    else if(state == pooling)
    begin
        if(cycle_counter <= 5'd1 && cycle_counter_c <= 5'd1)
            sram_wen_b0 <= 1'd0;
        else
            sram_wen_b0 <= 1'd1;
    end
    else
        sram_wen_b0 <= 1'd1;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_b1 <= 1'd1;
    else if(state == conv1)
    begin
        if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd1 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd5 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd9)
        begin
            if(cycle_counter == 5'd6 || cycle_counter == 5'd7 || cycle_counter == 5'd10 || cycle_counter == 5'd11 || cycle_counter == 5'd14 || cycle_counter == 5'd15 )
                sram_wen_b1 <= 1'd0;
            else
                sram_wen_b1 <= 1'd1;
        end
        else
            sram_wen_b1 <= 1'd1;
    end
    else if(state == pooling)
    begin
        if(cycle_counter <= 5'd3 && cycle_counter >= 5'd2 && cycle_counter_c <= 5'd1)
            sram_wen_b1 <= 1'd0;
        else
            sram_wen_b1 <= 1'd1;
    end
    else
        sram_wen_b1 <= 1'd1;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_b2 <= 1'd1;
    else if(state == conv1)
    begin
        if(cycle_counter_c == 5'd2 || cycle_counter_c == 5'd3 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd7 || cycle_counter_c == 5'd10 || cycle_counter_c == 5'd11)
        begin
            if(cycle_counter == 5'd4 || cycle_counter == 5'd5 || cycle_counter == 5'd8 || cycle_counter == 5'd9 || cycle_counter == 5'd12 || cycle_counter == 5'd13 )
                sram_wen_b2 <= 1'd0;
            else
                sram_wen_b2 <= 1'd1;
        end
        else
            sram_wen_b2 <= 1'd1;
    end
    else if(state == pooling)
    begin
        if(cycle_counter_c <= 5'd3 && cycle_counter_c >= 5'd2 && cycle_counter <= 5'd1)
            sram_wen_b2 <= 1'd0;
        else
            sram_wen_b2 <= 1'd1;
    end
    else
        sram_wen_b2 <= 1'd1;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_wen_b3 <= 1'd1;
    else if(state == conv1)
    begin
        if(cycle_counter_c == 5'd2 || cycle_counter_c == 5'd3 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd7 || cycle_counter_c == 5'd10 || cycle_counter_c == 5'd11)
        begin
            if(cycle_counter == 5'd6 || cycle_counter == 5'd7 || cycle_counter == 5'd10 || cycle_counter == 5'd11 || cycle_counter == 5'd14 || cycle_counter == 5'd15 )
                sram_wen_b3 <= 1'd0;
            else
                sram_wen_b3 <= 1'd1;
        end
        else
            sram_wen_b3 <= 1'd1;
    end
    else if(state == pooling)
    begin
        if(cycle_counter_c <= 5'd3 && cycle_counter_c >= 5'd2 && cycle_counter >= 5'd2 && cycle_counter <= 5'd3)
            sram_wen_b3 <= 1'd0;
        else
            sram_wen_b3 <= 1'd1;
    end
    else
        sram_wen_b3 <= 1'd1;
end
//*********************************/

//-------------address----------------//
always @(posedge clk )
begin
    if(!rst_n)
        sram_waddr_a <= 6'd0;
    else if(state == unshuffle)
    begin
        if(data_counter == 10'd785)
            sram_waddr_a <= 6'd0;
        else
            sram_waddr_a <= addr_counter + addr_control;
    end
    else if(state == conv2)
    begin
        if( sram_raddr_bias >= 6'd4 && sram_raddr_bias <= 6'd7)
        begin
            if(cycle_counter_c <= 5'd3)
            begin
                if(cycle_counter <= 5'd11 && cycle_counter >= 5'd8)
                    sram_waddr_a <= 6'd1;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd2;
                else
                    sram_waddr_a <= 6'd0;
            end
            else if(cycle_counter_c >= 5'd4 && cycle_counter_c <= 5'd7)
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd7;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd8;
                else
                    sram_waddr_a <= 6'd6;
            end
            else
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd13;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd14;
                else
                    sram_waddr_a <= 6'd12;
            end
        end
        else if( sram_raddr_bias >= 6'd8 && sram_raddr_bias <= 6'd11)
        begin
            if(cycle_counter_c <= 5'd3)
            begin
                if(cycle_counter <= 5'd11 && cycle_counter >= 5'd8)
                    sram_waddr_a <= 6'd4;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd5;
                else
                    sram_waddr_a <= 6'd3;
            end
            else if(cycle_counter_c >= 5'd4 && cycle_counter_c <= 5'd7)
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd10;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd11;
                else
                    sram_waddr_a <= 6'd9;
            end
            else
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd16;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd17;
                else
                    sram_waddr_a <= 6'd15;
            end
        end
        else if( sram_raddr_bias >= 6'd12 && sram_raddr_bias <= 6'd15)
        begin
            if(cycle_counter_c <= 5'd3)
            begin
                if(cycle_counter <= 5'd11 && cycle_counter >= 5'd8)
                    sram_waddr_a <= 6'd19;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd20;
                else
                    sram_waddr_a <= 6'd18;
            end
            else if(cycle_counter_c >= 5'd4 && cycle_counter_c <= 5'd7)
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd25;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd26;
                else
                    sram_waddr_a <= 6'd24;
            end
            else
            begin
                if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                    sram_waddr_a <= 6'd31;
                else if(cycle_counter == 5'd12 || cycle_counter == 5'd13)
                    sram_waddr_a <= 6'd32;
                else
                    sram_waddr_a <= 6'd30;
            end
        end
    end
    else
        sram_waddr_a <= 6'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        addr_control <= 6'd0;
    else if(state == unshuffle)
    begin
        if(flag && (flag_counter == 6'd7 || flag_counter == 6'd15 || flag_counter == 6'd23))
            addr_control <= addr_control + 6'd6;
        else
            addr_control <= addr_control;
    end
    else
        addr_control <= 6'd0;
end
//-----------------------------------//

//*********counter*********//
always @(posedge clk )
begin
    if(!rst_n)
        cycle_counter_o <= 5'd0;
    else if(state == unshuffle)
    begin
        if(cycle_counter_o == 5'd7 || (addr_counter == 6'd3 && cycle_counter_o == 5'd3) )
            cycle_counter_o <= 5'd0;
        else
            cycle_counter_o <= cycle_counter_o + 5'd1;
    end
    else if(state == read_weight || state == conv3)
        cycle_counter_o <= cycle_counter_o;
    else if(state == pooling)
    begin
        if(cycle_counter == 5'd4 && cycle_counter_c == 5'd3)
        begin
            if(cycle_counter_o == 5'd3)
                cycle_counter_o <= 5'd0;
            else
                cycle_counter_o <= cycle_counter_o + 5'd1;
        end
        else
            cycle_counter_o <= cycle_counter_o;
    end
    else
        cycle_counter_o <= 5'd0;
end
always @(posedge clk )
begin
    if(!rst_n)
        cycle_counter <= 5'd0;
    // else
    // begin
    //     case(state)
    //     unshuffle:
    //     begin

    //     end

    //     endcase
    // end
    else if(state == unshuffle)
    begin
        if(data_counter == 10'd785)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter_o;
    end
    else if(state == read_weight)
    begin
        if(cycle_counter == 5'd4)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter + 5'd1;
    end
    else if(state == conv1)
    begin
        if(cycle_counter == 5'd16)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter + 5'd1;
    end
    else if(state == conv2)
    begin
        if(cycle_counter == 5'd14)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter + 5'd1;
    end
    else if(state == conv3)
    begin
        if(cycle_counter == 5'd12)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter + 5'd1;
    end
    else if(state == pooling)
    begin
        if(cycle_counter == 5'd4)
            cycle_counter <= 5'd0;
        else
            cycle_counter <= cycle_counter + 5'd1;
    end
    else
        cycle_counter <= 5'd0;

end

always @(posedge clk )
begin
    if(!rst_n)
        cycle_counter_c <= 5'd0;
    else if(state == conv1)
    begin
        if(cycle_counter == 5'd16)
        begin
            if(cycle_counter_c == 5'd11)
                cycle_counter_c <= 5'd0;
            else
                cycle_counter_c <= cycle_counter_c + 5'd1;
        end
        else
            cycle_counter_c <= cycle_counter_c;
    end
    else if(state == conv2)
    begin
        if(cycle_counter == 5'd14)
        begin
            if(cycle_counter_c == 5'd9)
                cycle_counter_c <= 5'd0;
            else
                cycle_counter_c <= cycle_counter_c + 5'd1;
        end
    end
    else if(state == conv3)
    begin
        if(cycle_counter == 5'd12)
        begin
            if(cycle_counter_c == 5'd7)
                cycle_counter_c <= 5'd0;
            else
                cycle_counter_c <= cycle_counter_c + 5'd1;
        end
        else
            cycle_counter_c <= cycle_counter_c;
    end
    else if(state == pooling)
    begin
        if(cycle_counter == 5'd4)
        begin
            if(cycle_counter_c == 5'd3)
                cycle_counter_c <= 5'd0;
            else
                cycle_counter_c <= cycle_counter_c + 5'd1;
        end
        else
            cycle_counter_c <= cycle_counter_c;
    end
    else
        cycle_counter_c <= 5'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        addr_counter <= 6'd0;
    else if(state == unshuffle)
    begin
        if(cycle_counter == 5'd7)
            addr_counter <= addr_counter + 6'd1;
        else if(flag)
            addr_counter <= 6'd0;
        else
            addr_counter <= addr_counter;
    end
    else if(state == read_weight || state == pooling)
        addr_counter <= addr_counter;
    else if(state == conv3)
    begin
        if(cycle_counter_c == 5'd7 && cycle_counter == 5'd12)
        begin
            if(addr_counter == 6'd2)
                addr_counter <= 6'd0;
            else
                addr_counter <= addr_counter + 6'd1;
        end
        else
            addr_counter <= addr_counter;
    end

    else
        addr_counter <= 6'd0;
end
assign flag = (cycle_counter == 5'd3 && (addr_counter == 6'd3));
always @(posedge clk )
begin
    if(!rst_n)
        flag_r <= 1'd0;
    else if(flag)
        flag_r <= ~ flag_r;
    else
        flag_r <= flag_r;

end
always @(posedge clk )
begin
    if(!rst_n)
        flag2_r <= 1'd0;
    else if(flag && flag_r)
        flag2_r <= ~ flag2_r;
    else
        flag2_r <= flag2_r;

end
always @(posedge clk )
begin
    if(!rst_n)
        flag_counter <= 6'd0;
    else if(flag)
        flag_counter <= flag_counter + 6'd1;
    else
        flag_counter <= flag_counter;
end

always @(posedge clk )
begin
    if(!rst_n)
        data_counter <= 10'd0;
    else if(state == unshuffle)
    begin
        if(data_counter == 10'd785)
            data_counter <= 10'd0;
        else
            data_counter <= data_counter + 10'd1;
    end
    else
        data_counter <= 10'd0;
end
//************************//
//*********fsm*********//
always @(posedge clk )
begin
    if(!rst_n)
        state <= unshuffle;
    else
        state <= next_state;
end
always @(*)
begin
    case(state)
        unshuffle:
        begin
            if(data_counter == 10'd785)
                next_state = read_weight;
            else
                next_state = unshuffle;
        end
        read_weight:
        begin
            if(cycle_counter == 5'd4)
            begin
                if(sram_raddr_bias <= 6'd3)
                    next_state = conv1;
                else if(sram_raddr_bias <= 6'd15 && sram_raddr_bias >= 6'd4)
                    next_state = conv2;
                else if(sram_raddr_bias <= 6'd63 && sram_raddr_bias >= 6'd16)
                    next_state = conv3;
            end
            else
                next_state = read_weight;
        end
        conv1:
        begin
            if(cycle_counter_c == 5'd11 && cycle_counter == 5'd16)
                next_state = read_weight;
            else
                next_state = conv1;
        end
        conv2:
        begin
            if(cycle_counter_c == 5'd9 && cycle_counter == 5'd14)
                next_state = read_weight;
            else
                next_state = conv2;
        end
        conv3:
        begin
            if(cycle_counter_c == 5'd7 && cycle_counter == 5'd12)
            begin
                if(addr_counter == 6'd2)
                    next_state = pooling;
                else
                    next_state = read_weight;
            end
            else
                next_state = conv3;
        end
        pooling:
        begin
            if(cycle_counter_c == 5'd3 && cycle_counter == 5'd4)
                next_state = read_weight;
            else
                next_state = pooling;
        end
        default:
            next_state = state;
    endcase
end
//*********************//

//sram a write//
always @(posedge clk )
begin
    if(!rst_n)
        sram_wdata_a <= 192'd0;
    else if(state == unshuffle)
        sram_wdata_a <= {16{input_data}};
    // sram_wdata_a <= 192'd0;
    else if(state == conv2)
    begin
        if(cycle_counter >= 5'd4 && cycle_counter <= 5'd13)
            sram_wdata_a <= {16{conv1_result}};
        else
            sram_wdata_a <= 192'd0;
    end
    else
        sram_wdata_a <= 192'd0;
end
//---------------------------------------------//
//sram_wordmask//
always @(posedge clk )
begin
    if(!rst_n)
        wordmask_a <= 16'b1111111111111111;
    else if(state == unshuffle)
    begin
        if((flag_r ^ flag) && flag2_r)
        begin
            case(cycle_counter_o)
                5'd0,5'd4:
                    wordmask_a <= 16'b1111111111011111;
                5'd1,5'd5:
                    wordmask_a <= 16'b1111111111111101;
                5'd2,5'd6:
                    wordmask_a <= 16'b1111111111101111;
                5'd3,5'd7:
                    wordmask_a <= 16'b1111111111111110;
                default:
                    wordmask_a <= 16'b1111111111111111;
            endcase
        end
        else if((flag_r ^ flag)  && !flag2_r)
        begin
            case(cycle_counter_o)
                5'd0,5'd4:
                    wordmask_a <= 16'b1111111101111111;
                5'd1,5'd5:
                    wordmask_a <= 16'b1111111111110111;
                5'd2,5'd6:
                    wordmask_a <= 16'b1111111110111111;
                5'd3,5'd7:
                    wordmask_a <= 16'b1111111111111011;
                default:
                    wordmask_a <= 16'b1111111111111111;
            endcase
        end
        else if( (!flag_r && !flag2_r) || (flag && flag2_r && flag_r))
        begin
            case(cycle_counter_o)
                5'd0,5'd4:
                    wordmask_a <= 16'b0111111111111111;
                5'd1,5'd5:
                    wordmask_a <= 16'b1111011111111111;
                5'd2,5'd6:
                    wordmask_a <= 16'b1011111111111111;
                5'd3,5'd7:
                    wordmask_a <= 16'b1111101111111111;
                default:
                    wordmask_a <= 16'b1111111111111111;
            endcase
        end

        else if ((!flag_r && flag2_r) || ( (flag == 1'b1 ~^ flag_r == 1'b1) && !flag2_r  ))
        begin
            case(cycle_counter_o)
                5'd0,5'd4:
                    wordmask_a <= 16'b1101111111111111;
                5'd1,5'd5:
                    wordmask_a <= 16'b1111110111111111;
                5'd2,5'd6:
                    wordmask_a <= 16'b1110111111111111;
                5'd3,5'd7:
                    wordmask_a <= 16'b1111111011111111;
                default:
                    wordmask_a <= 16'b1111111111111111;
            endcase
        end

    end
    else
        wordmask_a <= 16'b1111111111111111;
end
//------------------mask-----------------//
always @(posedge clk )
begin
    if(!rst_n)
        sram_wordmask_a <= 16'b1111111111111111;
    else if(state == conv2)
    begin
        if( sram_raddr_bias == 6'd4 || sram_raddr_bias == 6'd8 || sram_raddr_bias == 6'd12)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 )
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b0111111111111111;
                else
                    sram_wordmask_a <= 16'b1011111111111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1101111111111111;
                else
                    sram_wordmask_a <= 16'b1110111111111111;
            end
        end
        else if(sram_raddr_bias == 6'd5 || sram_raddr_bias == 6'd9 || sram_raddr_bias == 6'd13)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 )
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111011111111111;
                else
                    sram_wordmask_a <= 16'b1111101111111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111110111111111;
                else
                    sram_wordmask_a <= 16'b1111111011111111;
            end
        end
        else if(sram_raddr_bias == 6'd6 || sram_raddr_bias == 6'd10 || sram_raddr_bias == 6'd14)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 )
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111111101111111;
                else
                    sram_wordmask_a <= 16'b1111111110111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111111111011111;
                else
                    sram_wordmask_a <= 16'b1111111111101111;
            end
        end
        else if(sram_raddr_bias == 6'd7 || sram_raddr_bias == 6'd11 || sram_raddr_bias == 6'd15)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 )
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111111111110111;
                else
                    sram_wordmask_a <= 16'b1111111111111011;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 )
                    sram_wordmask_a <= 16'b1111111111111101;
                else
                    sram_wordmask_a <= 16'b1111111111111110;
            end
        end
    end
    else
        sram_wordmask_a <= wordmask_a;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_wordmask_b <= 16'b1111111111111111;
    else if(state == conv1)
    begin
        if(sram_raddr_bias == 6'd0)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd10)
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b0111111111111111;
                else
                    sram_wordmask_b <= 16'b1011111111111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1101111111111111;
                else
                    sram_wordmask_b <= 16'b1110111111111111;
            end
        end
        else if(sram_raddr_bias == 6'd1)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd10)
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111011111111111;
                else
                    sram_wordmask_b <= 16'b1111101111111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111110111111111;
                else
                    sram_wordmask_b <= 16'b1111111011111111;
            end
        end
        else if(sram_raddr_bias == 6'd2)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd10)
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111111101111111;
                else
                    sram_wordmask_b <= 16'b1111111110111111;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111111111011111;
                else
                    sram_wordmask_b <= 16'b1111111111101111;
            end
        end
        else if(sram_raddr_bias == 6'd3)
        begin
            if(cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2 || cycle_counter_c == 5'd4 || cycle_counter_c == 5'd6 || cycle_counter_c == 5'd8 || cycle_counter_c == 5'd10)
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111111111110111;
                else
                    sram_wordmask_b <= 16'b1111111111111011;
            end
            else
            begin
                if(cycle_counter == 5'd4 || cycle_counter == 5'd6 || cycle_counter == 5'd8 || cycle_counter == 5'd10 || cycle_counter == 5'd12 || cycle_counter == 5'd14)
                    sram_wordmask_b <= 16'b1111111111111101;
                else
                    sram_wordmask_b <= 16'b1111111111111110;
            end
        end
    end
    else if(state == pooling)
    begin
        case(cycle_counter_o)
            5'd0:
            begin
                if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b0111111111111111;
                else if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1011111111111111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1101111111111111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1110111111111111;
                else
                    sram_wordmask_b <= 16'b1111111111111111;
            end
            5'd1:
            begin
                if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111011111111111;
                else if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111101111111111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111110111111111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111111011111111;
                else
                    sram_wordmask_b <= 16'b1111111111111111;
            end
            5'd2:
            begin
                if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111111101111111;
                else if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111111110111111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111111111011111;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111111111101111;
                else
                    sram_wordmask_b <= 16'b1111111111111111;
            end
            5'd3:
            begin
                if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111111111110111;
                else if((cycle_counter_c == 5'd0 || cycle_counter_c == 5'd2) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111111111111011;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd0 || cycle_counter == 5'd2))
                    sram_wordmask_b <= 16'b1111111111111101;
                else if((cycle_counter_c == 5'd1 || cycle_counter_c == 5'd3) && (cycle_counter == 5'd1 || cycle_counter == 5'd3))
                    sram_wordmask_b <= 16'b1111111111111110;
                else
                    sram_wordmask_b <= 16'b1111111111111111;
            end
        endcase

    end
    else
        sram_wordmask_b <= 16'b1111111111111111;
end

//------------------------------------//

//memory read address//

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_a0 <= 6'd0;
    else if(state == conv1)
    begin
        case(cycle_counter_c)
            5'd0,5'd1:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a0 <= 6'd0;
                    5'd2,5'd3:
                        sram_raddr_a0 <= 6'd1;
                    5'd6,5'd7:
                        sram_raddr_a0 <= 6'd2;
                    5'd10,5'd11:
                        sram_raddr_a0 <= 6'd3;
                    default:
                        sram_raddr_a0 <= 6'd0;
                endcase
            end
            5'd2,5'd3,5'd4,5'd5:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a0 <= 6'd6;
                    5'd2,5'd3:
                        sram_raddr_a0 <= 6'd7;
                    5'd6,5'd7:
                        sram_raddr_a0 <= 6'd8;
                    5'd10,5'd11:
                        sram_raddr_a0 <= 6'd9;
                    default:
                        sram_raddr_a0 <= 6'd0;
                endcase
            end
            5'd6,5'd7,5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a0 <= 6'd12;
                    5'd2,5'd3:
                        sram_raddr_a0 <= 6'd13;
                    5'd6,5'd7:
                        sram_raddr_a0 <= 6'd14;
                    5'd10,5'd11:
                        sram_raddr_a0 <= 6'd15;
                    default:
                        sram_raddr_a0 <= 6'd0;
                endcase
            end
            5'd10,5'd11:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a0 <= 6'd18;
                    5'd2,5'd3:
                        sram_raddr_a0 <= 6'd19;
                    5'd6,5'd7:
                        sram_raddr_a0 <= 6'd20;
                    5'd10,5'd11:
                        sram_raddr_a0 <= 6'd21;
                    default:
                        sram_raddr_a0 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_a0 <= 6'd0;
        endcase
    end
    else if(state == conv3)
    begin
        if(addr_counter == 6'd0)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd0;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd1;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd2;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd6;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd7;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd8;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd12;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd13;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd14;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                default:
                    sram_raddr_a0 <= sram_raddr_a0;
            endcase
        end
        else if(addr_counter == 6'd1)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd3;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd4;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd5;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd9;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd10;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd11;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd15;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd16;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd17;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                default:
                    sram_raddr_a0 <= sram_raddr_a0;
            endcase
        end
        else if(addr_counter == 6'd2)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd18;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd19;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd20;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd24;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd25;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd26;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a0 <= 6'd30;
                        5'd2,5'd3:
                            sram_raddr_a0 <= 6'd31;
                        5'd6,5'd7:
                            sram_raddr_a0 <= 6'd32;
                        default:
                            sram_raddr_a0 <= sram_raddr_a0;
                    endcase
                end
                default:
                    sram_raddr_a0 <= sram_raddr_a0;
            endcase
        end
    end
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_a1 <= 6'd0;
    else if(state == conv1)
    begin
        case(cycle_counter_c)
            5'd0,5'd1:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a1 <= 6'd0;
                    5'd4,5'd5:
                        sram_raddr_a1 <= 6'd1;
                    5'd8,5'd9:
                        sram_raddr_a1 <= 6'd2;
                    default:
                        sram_raddr_a1 <= 6'd0;
                endcase
            end
            5'd2,5'd3,5'd4,5'd5:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a1 <= 6'd6;
                    5'd4,5'd5:
                        sram_raddr_a1 <= 6'd7;
                    5'd8,5'd9:
                        sram_raddr_a1 <= 6'd8;
                    default:
                        sram_raddr_a1 <= 6'd0;
                endcase
            end
            5'd6,5'd7,5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a1 <= 6'd12;
                    5'd4,5'd5:
                        sram_raddr_a1 <= 6'd13;
                    5'd8,5'd9:
                        sram_raddr_a1 <= 6'd14;
                    default:
                        sram_raddr_a1 <= 6'd0;
                endcase
            end
            5'd10,5'd11:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a1 <= 6'd18;
                    5'd4,5'd5:
                        sram_raddr_a1 <= 6'd19;
                    5'd8,5'd9:
                        sram_raddr_a1 <= 6'd20;
                    default:
                        sram_raddr_a1 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_a1 <= 6'd0;
        endcase
    end
    else if(state == conv3)
    begin
        if(addr_counter == 6'd0)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd0;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd1;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd6;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd7;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd12;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd13;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a1 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd1)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd3;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd4;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd9;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd10;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd15;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd16;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a1 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd2)
        begin
            case(cycle_counter_c)
                5'd0,5'd1:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd18;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd19;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd2,5'd3,5'd4,5'd5:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd24;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd25;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a1 <= 6'd30;
                        5'd4,5'd5:
                            sram_raddr_a1 <= 6'd31;
                        default:
                            sram_raddr_a1 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a1 <= 6'd0;
            endcase
        end
    end
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_a2 <= 6'd0;
    else if(state == conv1)
    begin
        case(cycle_counter_c)
            5'd0,5'd1,5'd2,5'd3:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a2 <= 6'd0;
                    5'd2,5'd3:
                        sram_raddr_a2 <= 6'd1;
                    5'd6,5'd7:
                        sram_raddr_a2 <= 6'd2;
                    5'd10,5'd11:
                        sram_raddr_a2 <= 6'd3;
                    default:
                        sram_raddr_a2 <= 6'd0;
                endcase
            end
            5'd4,5'd5,5'd6,5'd7:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a2 <= 6'd6;
                    5'd2,5'd3:
                        sram_raddr_a2 <= 6'd7;
                    5'd6,5'd7:
                        sram_raddr_a2 <= 6'd8;
                    5'd10,5'd11:
                        sram_raddr_a2 <= 6'd9;
                    default:
                        sram_raddr_a2 <= 6'd0;
                endcase
            end
            5'd8,5'd9,5'd10,5'd11:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_a2 <= 6'd12;
                    5'd2,5'd3:
                        sram_raddr_a2 <= 6'd13;
                    5'd6,5'd7:
                        sram_raddr_a2 <= 6'd14;
                    5'd10,5'd11:
                        sram_raddr_a2 <= 6'd15;
                    default:
                        sram_raddr_a2 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_a2 <= 6'd0;
        endcase
    end
    else if(state == conv3)
    begin
        if(addr_counter == 6'd0)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd0;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd1;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd2;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd6;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd7;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd8;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a2 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd1)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd3;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd4;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd5;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd9;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd10;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd11;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a2 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd2)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd18;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd19;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd20;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0:
                            sram_raddr_a2 <= 6'd24;
                        5'd2,5'd3:
                            sram_raddr_a2 <= 6'd25;
                        5'd6,5'd7:
                            sram_raddr_a2 <= 6'd26;
                        default:
                            sram_raddr_a2 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a2 <= 6'd0;
            endcase
        end
    end
end


always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_a3 <= 6'd0;
    else if(state == conv1)
    begin
        case(cycle_counter_c)
            5'd0,5'd1,5'd2,5'd3:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a3 <= 6'd0;
                    5'd4,5'd5:
                        sram_raddr_a3 <= 6'd1;
                    5'd8,5'd9:
                        sram_raddr_a3 <= 6'd2;
                    default:
                        sram_raddr_a3 <= 6'd0;
                endcase
            end
            5'd4,5'd5,5'd6,5'd7:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a3 <= 6'd6;
                    5'd4,5'd5:
                        sram_raddr_a3 <= 6'd7;
                    5'd8,5'd9:
                        sram_raddr_a3 <= 6'd8;
                    default:
                        sram_raddr_a3 <= 6'd0;
                endcase
            end
            5'd8,5'd9,5'd10,5'd11:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_a3 <= 6'd12;
                    5'd4,5'd5:
                        sram_raddr_a3 <= 6'd13;
                    5'd8,5'd9:
                        sram_raddr_a3 <= 6'd14;
                    default:
                        sram_raddr_a3 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_a3 <= 6'd0;
        endcase
    end
    else if(state == conv3)
    begin
        if(addr_counter == 6'd0)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd0;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd1;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd6;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd7;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a3 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd1)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd3;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd4;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd9;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd10;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a3 <= 6'd0;
            endcase
        end
        else if(addr_counter == 6'd2)
        begin
            case(cycle_counter_c)
                5'd0,5'd1,5'd2,5'd3:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd18;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd19;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                5'd4,5'd5,5'd6,5'd7:
                begin
                    case(cycle_counter)
                        5'd0,5'd1:
                            sram_raddr_a3 <= 6'd24;
                        5'd4,5'd5:
                            sram_raddr_a3 <= 6'd25;
                        default:
                            sram_raddr_a3 <= 6'd0;
                    endcase
                end
                default:
                    sram_raddr_a3 <= 6'd0;
            endcase
        end
    end
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_b0 <= 6'd0;
    else if(state == conv2)
    begin
        case(cycle_counter_c)
            5'd0,5'd1:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b0 <= 6'd0;
                    5'd2,5'd3:
                        sram_raddr_b0 <= 6'd1;
                    5'd6,5'd7:
                        sram_raddr_b0 <= 6'd2;
                    default:
                        sram_raddr_b0 <= 6'd0;
                endcase
            end
            5'd2,5'd3,5'd4,5'd5:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b0 <= 6'd6;
                    5'd2,5'd3:
                        sram_raddr_b0 <= 6'd7;
                    5'd6,5'd7:
                        sram_raddr_b0 <= 6'd8;
                    default:
                        sram_raddr_b0 <= 6'd0;
                endcase
            end
            5'd6,5'd7,5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b0 <= 6'd12;
                    5'd2,5'd3:
                        sram_raddr_b0 <= 6'd13;
                    5'd6,5'd7:
                        sram_raddr_b0 <= 6'd14;
                    default:
                        sram_raddr_b0 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_b0 <= 6'd0;
        endcase
    end
end


always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_b1 <= 6'd0;
    else if(state == conv2)
    begin
        case(cycle_counter_c)
            5'd0,5'd1:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b1 <= 6'd0;
                    5'd4,5'd5:
                        sram_raddr_b1 <= 6'd1;
                    5'd8,5'd9:
                        sram_raddr_b1 <= 6'd2;
                    default:
                        sram_raddr_b1 <= 6'd0;
                endcase
            end
            5'd2,5'd3,5'd4,5'd5:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b1 <= 6'd6;
                    5'd4,5'd5:
                        sram_raddr_b1 <= 6'd7;
                    5'd8,5'd9:
                        sram_raddr_b1 <= 6'd8;
                    default:
                        sram_raddr_b1 <= 6'd0;
                endcase
            end
            5'd6,5'd7,5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b1 <= 6'd12;
                    5'd4,5'd5:
                        sram_raddr_b1 <= 6'd13;
                    5'd8,5'd9:
                        sram_raddr_b1 <= 6'd14;
                    default:
                        sram_raddr_b1 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_b1 <= 6'd0;
        endcase
    end
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_b2 <= 6'd0;
    else if(state == conv2)
    begin
        case(cycle_counter_c)
            5'd0,5'd1,5'd2,5'd3:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b2 <= 6'd0;
                    5'd2,5'd3:
                        sram_raddr_b2 <= 6'd1;
                    5'd6,5'd7:
                        sram_raddr_b2 <= 6'd2;
                    default:
                        sram_raddr_b2 <= 6'd0;
                endcase
            end
            5'd4,5'd5,5'd6,5'd7:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b2 <= 6'd6;
                    5'd2,5'd3:
                        sram_raddr_b2 <= 6'd7;
                    5'd6,5'd7:
                        sram_raddr_b2 <= 6'd8;
                    default:
                        sram_raddr_b2 <= 6'd0;
                endcase
            end
            5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0:
                        sram_raddr_b2 <= 6'd12;
                    5'd2,5'd3:
                        sram_raddr_b2 <= 6'd13;
                    5'd6,5'd7:
                        sram_raddr_b2 <= 6'd14;
                    default:
                        sram_raddr_b2 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_b2 <= 6'd0;
        endcase
    end
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_b3 <= 6'd0;
    else if(state == conv2)
    begin
        case(cycle_counter_c)
            5'd0,5'd1,5'd2,5'd3:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b3 <= 6'd0;
                    5'd4,5'd5:
                        sram_raddr_b3 <= 6'd1;
                    5'd8,5'd9:
                        sram_raddr_b3 <= 6'd2;
                    default:
                        sram_raddr_b3 <= 6'd0;
                endcase
            end
            5'd4,5'd5,5'd6,5'd7:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b3 <= 6'd6;
                    5'd4,5'd5:
                        sram_raddr_b3 <= 6'd7;
                    5'd8,5'd9:
                        sram_raddr_b3 <= 6'd8;
                    default:
                        sram_raddr_b3 <= 6'd0;
                endcase
            end
            5'd8,5'd9:
            begin
                case(cycle_counter)
                    5'd0,5'd1:
                        sram_raddr_b3 <= 6'd12;
                    5'd4,5'd5:
                        sram_raddr_b3 <= 6'd13;
                    5'd8,5'd9:
                        sram_raddr_b3 <= 6'd14;
                    default:
                        sram_raddr_b3 <= 6'd0;
                endcase
            end
            default:
                sram_raddr_b3 <= 6'd0;
        endcase
    end
end
//-----/

//weight bias address//
always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_weight <= 10'd0;
    else if(state == read_weight )
    begin
        if(cycle_counter < 5'd4)
            sram_raddr_weight <= sram_raddr_weight + 10'd1;
        else
            sram_raddr_weight <= sram_raddr_weight;

    end
    else
        sram_raddr_weight <= sram_raddr_weight;
end

always @(posedge clk )
begin
    if(!rst_n)
        sram_raddr_bias <= 6'd0;
    else if(state == conv1)
    begin
        if(cycle_counter_c == 5'd11 && cycle_counter == 5'd16)
            sram_raddr_bias <= sram_raddr_bias + 6'd1;
        else
            sram_raddr_bias <= sram_raddr_bias;
    end
    else if(state == conv2)
    begin
        if(cycle_counter_c == 5'd9 && cycle_counter == 5'd14)
            sram_raddr_bias <= sram_raddr_bias + 6'd1;
        else
            sram_raddr_bias <= sram_raddr_bias;
    end
    else if(state == conv3)
    begin
        if(cycle_counter_c == 5'd7 && cycle_counter == 5'd12 && addr_counter == 6'd2)
            sram_raddr_bias <= sram_raddr_bias + 6'd1;
        else
            sram_raddr_bias <= sram_raddr_bias;
    end
    else
        sram_raddr_bias <= sram_raddr_bias;
end



//--------------//
// read_weight //
always @(posedge clk )
begin
    if(!rst_n)
        weight_ch0_r <= 72'd0;
    else if(state == read_weight)
    begin
        if(cycle_counter == 5'd1)
            weight_ch0_r <= sram_rdata_weight;
        else
            weight_ch0_r <= weight_ch0_r;
    end
    else
        weight_ch0_r <= weight_ch0_r;
end

always @(posedge clk )
begin
    if(!rst_n)
        weight_ch1_r <= 72'd0;
    else if(state == read_weight)
    begin
        if(cycle_counter == 5'd2)
            weight_ch1_r <= sram_rdata_weight;
        else
            weight_ch1_r <= weight_ch1_r;
    end
    else
        weight_ch1_r <= weight_ch1_r;
end

always @(posedge clk )
begin
    if(!rst_n)
        weight_ch2_r <= 72'd0;
    else if(state == read_weight)
    begin
        if(cycle_counter == 5'd3)
            weight_ch2_r <= sram_rdata_weight;
        else
            weight_ch2_r <= weight_ch2_r;
    end
    else
        weight_ch2_r <= weight_ch2_r;
end

always @(posedge clk )
begin
    if(!rst_n)
        weight_ch3_r <= 72'd0;
    else if(state == read_weight)
    begin
        if(cycle_counter == 5'd4)
            weight_ch3_r <= sram_rdata_weight;
        else
            weight_ch3_r <= weight_ch3_r;
    end
    else
        weight_ch3_r <= weight_ch3_r;
end

always @(posedge clk )
begin
    if(!rst_n)
        bias_r <= 8'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
        bias_r <= sram_rdata_bias;
    else
        bias_r <= bias_r;
end
assign bias_w = bias_r << 8;

assign ker0_ch0 = weight_ch0_r[71:64];
assign ker1_ch0 = weight_ch0_r[63:56];
assign ker2_ch0 = weight_ch0_r[55:48];
assign ker3_ch0 = weight_ch0_r[47:40];
assign ker4_ch0 = weight_ch0_r[39:32];
assign ker5_ch0 = weight_ch0_r[31:24];
assign ker6_ch0 = weight_ch0_r[23:16];
assign ker7_ch0 = weight_ch0_r[15:8];
assign ker8_ch0 = weight_ch0_r[7:0];

assign ker0_ch1 = weight_ch1_r[71:64];
assign ker1_ch1 = weight_ch1_r[63:56];
assign ker2_ch1 = weight_ch1_r[55:48];
assign ker3_ch1 = weight_ch1_r[47:40];
assign ker4_ch1 = weight_ch1_r[39:32];
assign ker5_ch1 = weight_ch1_r[31:24];
assign ker6_ch1 = weight_ch1_r[23:16];
assign ker7_ch1 = weight_ch1_r[15:8];
assign ker8_ch1 = weight_ch1_r[7:0];

assign ker0_ch2 = weight_ch2_r[71:64];
assign ker1_ch2 = weight_ch2_r[63:56];
assign ker2_ch2 = weight_ch2_r[55:48];
assign ker3_ch2 = weight_ch2_r[47:40];
assign ker4_ch2 = weight_ch2_r[39:32];
assign ker5_ch2 = weight_ch2_r[31:24];
assign ker6_ch2 = weight_ch2_r[23:16];
assign ker7_ch2 = weight_ch2_r[15:8];
assign ker8_ch2 = weight_ch2_r[7:0];

assign ker0_ch3 = weight_ch3_r[71:64];
assign ker1_ch3 = weight_ch3_r[63:56];
assign ker2_ch3 = weight_ch3_r[55:48];
assign ker3_ch3 = weight_ch3_r[47:40];
assign ker4_ch3 = weight_ch3_r[39:32];
assign ker5_ch3 = weight_ch3_r[31:24];
assign ker6_ch3 = weight_ch3_r[23:16];
assign ker7_ch3 = weight_ch3_r[15:8];
assign ker8_ch3 = weight_ch3_r[7:0];
// mul //
assign mul0_ch0 = ker0_ch0 * feature_map_0_ch0;
assign mul1_ch0 = ker1_ch0 * feature_map_1_ch0;
assign mul2_ch0 = ker2_ch0 * feature_map_2_ch0;
assign mul3_ch0 = ker3_ch0 * feature_map_3_ch0;
assign mul4_ch0 = ker4_ch0 * feature_map_4_ch0;
assign mul5_ch0 = ker5_ch0 * feature_map_5_ch0;
assign mul6_ch0 = ker6_ch0 * feature_map_6_ch0;
assign mul7_ch0 = ker7_ch0 * feature_map_7_ch0;
assign mul8_ch0 = ker8_ch0 * feature_map_8_ch0;

assign mul0_ch1 = ker0_ch1 * feature_map_0_ch1;
assign mul1_ch1 = ker1_ch1 * feature_map_1_ch1;
assign mul2_ch1 = ker2_ch1 * feature_map_2_ch1;
assign mul3_ch1 = ker3_ch1 * feature_map_3_ch1;
assign mul4_ch1 = ker4_ch1 * feature_map_4_ch1;
assign mul5_ch1 = ker5_ch1 * feature_map_5_ch1;
assign mul6_ch1 = ker6_ch1 * feature_map_6_ch1;
assign mul7_ch1 = ker7_ch1 * feature_map_7_ch1;
assign mul8_ch1 = ker8_ch1 * feature_map_8_ch1;

assign mul0_ch2 = ker0_ch2 * feature_map_0_ch2;
assign mul1_ch2 = ker1_ch2 * feature_map_1_ch2;
assign mul2_ch2 = ker2_ch2 * feature_map_2_ch2;
assign mul3_ch2 = ker3_ch2 * feature_map_3_ch2;
assign mul4_ch2 = ker4_ch2 * feature_map_4_ch2;
assign mul5_ch2 = ker5_ch2 * feature_map_5_ch2;
assign mul6_ch2 = ker6_ch2 * feature_map_6_ch2;
assign mul7_ch2 = ker7_ch2 * feature_map_7_ch2;
assign mul8_ch2 = ker8_ch2 * feature_map_8_ch2;

assign mul0_ch3 = ker0_ch3 * feature_map_0_ch3;
assign mul1_ch3 = ker1_ch3 * feature_map_1_ch3;
assign mul2_ch3 = ker2_ch3 * feature_map_2_ch3;
assign mul3_ch3 = ker3_ch3 * feature_map_3_ch3;
assign mul4_ch3 = ker4_ch3 * feature_map_4_ch3;
assign mul5_ch3 = ker5_ch3 * feature_map_5_ch3;
assign mul6_ch3 = ker6_ch3 * feature_map_6_ch3;
assign mul7_ch3 = ker7_ch3 * feature_map_7_ch3;
assign mul8_ch3 = ker8_ch3 * feature_map_8_ch3;


assign mul_result_add_ch0 = mul0_ch0 + mul1_ch0 + mul2_ch0 + mul3_ch0  + mul4_ch0  + mul5_ch0  + mul6_ch0  + mul7_ch0  + mul8_ch0  ;
assign mul_result_add_ch1 = mul0_ch1 + mul1_ch1 + mul2_ch1 + mul3_ch1  + mul4_ch1  + mul5_ch1  + mul6_ch1  + mul7_ch1  + mul8_ch1  ;
assign mul_result_add_ch2 = mul0_ch2 + mul1_ch2 + mul2_ch2 + mul3_ch2  + mul4_ch2  + mul5_ch2  + mul6_ch2  + mul7_ch2  + mul8_ch2  ;
assign mul_result_add_ch3 = mul0_ch3 + mul1_ch3 + mul2_ch3 + mul3_ch3  + mul4_ch3  + mul5_ch3  + mul6_ch3  + mul7_ch3  + mul8_ch3  ;
assign mul_result_add = mul_result_add_ch0 + mul_result_add_ch1 + mul_result_add_ch2 + mul_result_add_ch3 ;
// assign  mul_result_add_bias = (state == conv3 && cycle_counter >= 5'd4 && cycle_counter <= 5'd11) ?  (pooling_reg[cycle_counter_c] [cycle_counter_sub4] + bias_w) : ( (state != conv3 ) ? (mul_result_add + bias_w) : 25'd0  )  ;
always @(*)
begin
    if(state == conv3)
    begin
        if(cycle_counter >= 5'd4 && cycle_counter <= 5'd11)
            mul_result_add_bias = mul_result_add + pooling_reg[cycle_counter_c] [cycle_counter_sub4] + bias_w;
        else
            mul_result_add_bias = 25'd0;
    end
    else
        mul_result_add_bias = mul_result_add + bias_w;  //add bias
end
// assign  mul_result_add_bias = (state == conv3 && cycle_counter >= 5'd4 && cycle_counter <= 5'd11) ?  (pooling_reg[cycle_counter_c] [cycle_counter_sub4] + bias_w) : (mul_result_add + bias_w);
assign relu = (mul_result_add_bias[24]) ? 25'd0 : mul_result_add_bias;   //relu
assign quantize = (state == pooling) ? pooling_result : relu;
assign q_output = (quantize + 25'd64) >>> 7 ;              //quantize
always @(*)
begin
    if(q_output > 2047)
        conv1_result = 12'd2047;
    else if(q_output < -2048)
        conv1_result = -12'd2048;
    else
        conv1_result = q_output;
end


//------sram b write------//
always @(posedge clk )
begin
    if(!rst_n)
        sram_wdata_b <= 192'd0;
    else if(state == conv1)
    begin
        if(cycle_counter >= 5'd4 && cycle_counter <= 5'd15)
            sram_wdata_b <= {16{conv1_result}};
        else
            sram_wdata_b <= 192'd0;
    end
    else if(state == pooling)
    begin
        if(cycle_counter >= 5'd0 && cycle_counter <= 5'd3)
            sram_wdata_b <= {16{conv1_result}};
        else
            sram_wdata_b <= 192'd0;
    end
    else
        sram_wdata_b <= 192'd0;
end


always @(posedge clk )
begin
    if(!rst_n)
        sram_waddr_b <= 6'd0;
    else if(state == unshuffle)
        sram_waddr_b <= 6'd0;
    else if(state == conv1)
    begin
        if(cycle_counter_c <= 5'd3)
        begin
            if(cycle_counter <= 5'd11 && cycle_counter >= 5'd8)
                sram_waddr_b <= 6'd1;
            else if(cycle_counter <= 5'd15 && cycle_counter >= 5'd12)
                sram_waddr_b <= 6'd2;
            else
                sram_waddr_b <= 6'd0;
        end

        else if(cycle_counter_c >= 5'd4 && cycle_counter_c <= 5'd7)
        begin
            if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                sram_waddr_b <= 6'd7;
            else if(cycle_counter >= 5'd12 && cycle_counter <= 5'd15)
                sram_waddr_b <= 6'd8;
            else
                sram_waddr_b <= 6'd6;
        end
        else
        begin
            if(cycle_counter >= 5'd8 && cycle_counter <= 5'd11)
                sram_waddr_b <= 6'd13;
            else if(cycle_counter >= 5'd12 && cycle_counter <= 5'd15)
                sram_waddr_b <= 6'd14;
            else
                sram_waddr_b <= 6'd12;
        end
    end
    else if(state == read_weight || state == conv3)
        sram_waddr_b <= sram_waddr_b;
    else if(state == pooling)
    begin
        if(cycle_counter == 5'd4 && cycle_counter_c == 5'd3 && cycle_counter_o == 5'd3)
            sram_waddr_b <= sram_waddr_b + 6'd1;
        // else
        //     sram_waddr_b <= sram_waddr_b;
    end
    else
        sram_waddr_b <= 6'd0;

end
//==============================//
assign memory_select_0 = (state == conv1 || state == conv3) ? a0_r : b0_r;
assign memory_select_1 = (state == conv1 || state == conv3) ? a1_r : b1_r;
assign memory_select_2 = (state == conv1 || state == conv3) ? a2_r : b2_r;
assign memory_select_3 = (state == conv1 || state == conv3) ? a3_r : b3_r;
//------------ch0------------//
always @(posedge clk )
begin
    if(!rst_n)
        feature_map_0_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 || state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch0 <= memory_select_0[191:180];
                else
                    feature_map_0_ch0 <= feature_map_1_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch0 <= memory_select_0[167:156];
                else
                    feature_map_0_ch0 <= feature_map_1_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch0 <= memory_select_2[191:180];
                else
                    feature_map_0_ch0 <= feature_map_1_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch0 <= memory_select_2[167:156];
                else
                    feature_map_0_ch0 <= feature_map_1_ch0;
            end
            default:
                feature_map_0_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_0_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_1_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch0 <= memory_select_0[179:168];
                else
                    feature_map_1_ch0 <= feature_map_2_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch0 <= memory_select_0[155:144];
                else
                    feature_map_1_ch0 <= feature_map_2_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch0 <= memory_select_2[179:168];
                else
                    feature_map_1_ch0 <= feature_map_2_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch0 <= memory_select_2[155:144];
                else
                    feature_map_1_ch0 <= feature_map_2_ch0;
            end
            default:
                feature_map_1_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_1_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_2_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch0 <= memory_select_1[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch0 <= memory_select_1[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch0 <= memory_select_0[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch0 <= memory_select_0[179:168];
                    default:
                        feature_map_2_ch0 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch0 <= memory_select_1[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch0 <= memory_select_1[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch0 <= memory_select_0[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch0 <= memory_select_0[155:144];
                    default:
                        feature_map_2_ch0 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch0 <= memory_select_3[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch0 <= memory_select_3[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch0 <= memory_select_2[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch0 <= memory_select_2[179:168];
                    default:
                        feature_map_2_ch0 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch0 <= memory_select_3[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch0 <= memory_select_3[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch0 <= memory_select_2[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch0 <= memory_select_2[155:144];
                    default:
                        feature_map_2_ch0 <= 12'd0;
                endcase
            end
            default:
                feature_map_2_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_2_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_3_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch0 <= memory_select_0[167:156];
                else
                    feature_map_3_ch0 <= feature_map_4_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch0 <= memory_select_2[191:180];
                else
                    feature_map_3_ch0 <= feature_map_4_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch0 <= memory_select_2[167:156];
                else
                    feature_map_3_ch0 <= feature_map_4_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch0 <= memory_select_0[191:180];
                else
                    feature_map_3_ch0 <= feature_map_4_ch0;
            end
            default:
                feature_map_3_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_3_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_4_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch0 <= memory_select_0[155:144];
                else
                    feature_map_4_ch0 <= feature_map_5_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch0 <= memory_select_2[179:168];
                else
                    feature_map_4_ch0 <= feature_map_5_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch0 <= memory_select_2[155:144];
                else
                    feature_map_4_ch0 <= feature_map_5_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch0 <= memory_select_0[179:168];
                else
                    feature_map_4_ch0 <= feature_map_5_ch0;
            end
            default:
                feature_map_4_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_4_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_5_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch0 <= memory_select_1[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch0 <= memory_select_1[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch0 <= memory_select_0[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch0 <= memory_select_0[155:144];
                    default:
                        feature_map_5_ch0 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch0 <= memory_select_3[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch0 <= memory_select_3[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch0 <= memory_select_2[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch0 <= memory_select_2[179:168];
                    default:
                        feature_map_5_ch0 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch0 <= memory_select_3[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch0 <= memory_select_3[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch0 <= memory_select_2[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch0 <= memory_select_2[155:144];
                    default:
                        feature_map_5_ch0 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch0 <= memory_select_1[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch0 <= memory_select_1[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch0 <= memory_select_0[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch0 <= memory_select_0[179:168];
                    default:
                        feature_map_5_ch0 <= 12'd0;
                endcase
            end
            default:
                feature_map_5_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_5_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_6_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch0 <= memory_select_2[191:180];
                else
                    feature_map_6_ch0 <= feature_map_7_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch0 <= memory_select_2[167:156];
                else
                    feature_map_6_ch0 <= feature_map_7_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch0 <= memory_select_0[191:180];
                else
                    feature_map_6_ch0 <= feature_map_7_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch0 <= memory_select_0[167:156];
                else
                    feature_map_6_ch0 <= feature_map_7_ch0;
            end
            default:
                feature_map_6_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_6_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_7_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch0 <= memory_select_2[179:168];
                else
                    feature_map_7_ch0 <= feature_map_8_ch0;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch0 <= memory_select_2[155:144];
                else
                    feature_map_7_ch0 <= feature_map_8_ch0;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch0 <= memory_select_0[179:168];
                else
                    feature_map_7_ch0 <= feature_map_8_ch0;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch0 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch0 <= memory_select_0[155:144];
                else
                    feature_map_7_ch0 <= feature_map_8_ch0;
            end
            default:
                feature_map_7_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_7_ch0 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_8_ch0 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch0 <= memory_select_3[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch0 <= memory_select_3[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch0 <= memory_select_2[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch0 <= memory_select_2[179:168];
                    default:
                        feature_map_8_ch0 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch0 <= memory_select_3[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch0 <= memory_select_3[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch0 <= memory_select_2[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch0 <= memory_select_2[155:144];
                    default:
                        feature_map_8_ch0 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch0 <= memory_select_1[191:180];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch0 <= memory_select_1[179:168];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch0 <= memory_select_0[191:180];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch0 <= memory_select_0[179:168];
                    default:
                        feature_map_8_ch0 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch0 <= memory_select_1[167:156];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch0 <= memory_select_1[155:144];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch0 <= memory_select_0[167:156];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch0 <= memory_select_0[155:144];
                    default:
                        feature_map_8_ch0 <= 12'd0;
                endcase
            end
            default:
                feature_map_8_ch0 <= 12'd0;
        endcase
    end
    else
        feature_map_8_ch0 <= 12'd0;
end
//======//
//------------ch1------------//
always @(posedge clk )
begin
    if(!rst_n)
        feature_map_0_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch1 <= memory_select_0[143:132];
                else
                    feature_map_0_ch1 <= feature_map_1_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch1 <= memory_select_0[119:108];
                else
                    feature_map_0_ch1 <= feature_map_1_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch1 <= memory_select_2[143:132];
                else
                    feature_map_0_ch1 <= feature_map_1_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch1 <= memory_select_2[119:108];
                else
                    feature_map_0_ch1 <= feature_map_1_ch1;
            end
            default:
                feature_map_0_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_0_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_1_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch1 <= memory_select_0[131:120];
                else
                    feature_map_1_ch1 <= feature_map_2_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch1 <= memory_select_0[107:96];
                else
                    feature_map_1_ch1 <= feature_map_2_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch1 <= memory_select_2[131:120];
                else
                    feature_map_1_ch1 <= feature_map_2_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch1 <= memory_select_2[107:96];
                else
                    feature_map_1_ch1 <= feature_map_2_ch1;
            end
            default:
                feature_map_1_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_1_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_2_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch1 <= memory_select_1[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch1 <= memory_select_1[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch1 <= memory_select_0[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch1 <= memory_select_0[131:120];
                    default:
                        feature_map_2_ch1 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch1 <= memory_select_1[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch1 <= memory_select_1[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch1 <= memory_select_0[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch1 <= memory_select_0[107:96];
                    default:
                        feature_map_2_ch1 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch1 <= memory_select_3[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch1 <= memory_select_3[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch1 <= memory_select_2[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch1 <= memory_select_2[131:120];
                    default:
                        feature_map_2_ch1 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch1 <= memory_select_3[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch1 <= memory_select_3[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch1 <= memory_select_2[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch1 <= memory_select_2[107:96];
                    default:
                        feature_map_2_ch1 <= 12'd0;
                endcase
            end
            default:
                feature_map_2_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_2_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_3_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch1 <= memory_select_0[119:108];
                else
                    feature_map_3_ch1 <= feature_map_4_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch1 <= memory_select_2[143:132];
                else
                    feature_map_3_ch1 <= feature_map_4_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch1 <= memory_select_2[119:108];
                else
                    feature_map_3_ch1 <= feature_map_4_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch1 <= memory_select_0[143:132];
                else
                    feature_map_3_ch1 <= feature_map_4_ch1;
            end
            default:
                feature_map_3_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_3_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_4_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch1 <= memory_select_0[107:96];
                else
                    feature_map_4_ch1 <= feature_map_5_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch1 <= memory_select_2[131:120];
                else
                    feature_map_4_ch1 <= feature_map_5_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch1 <= memory_select_2[107:96];
                else
                    feature_map_4_ch1 <= feature_map_5_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch1 <= memory_select_0[131:120];
                else
                    feature_map_4_ch1 <= feature_map_5_ch1;
            end
            default:
                feature_map_4_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_4_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_5_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch1 <= memory_select_1[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch1 <= memory_select_1[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch1 <= memory_select_0[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch1 <= memory_select_0[107:96];
                    default:
                        feature_map_5_ch1 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch1 <= memory_select_3[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch1 <= memory_select_3[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch1 <= memory_select_2[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch1 <= memory_select_2[131:120];
                    default:
                        feature_map_5_ch1 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch1 <= memory_select_3[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch1 <= memory_select_3[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch1 <= memory_select_2[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch1 <= memory_select_2[107:96];
                    default:
                        feature_map_5_ch1 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch1 <= memory_select_1[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch1 <= memory_select_1[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch1 <= memory_select_0[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch1 <= memory_select_0[131:120];
                    default:
                        feature_map_5_ch1 <= 12'd0;
                endcase
            end
            default:
                feature_map_5_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_5_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_6_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch1 <= memory_select_2[143:132];
                else
                    feature_map_6_ch1 <= feature_map_7_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch1 <= memory_select_2[119:108];
                else
                    feature_map_6_ch1 <= feature_map_7_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch1 <= memory_select_0[143:132];
                else
                    feature_map_6_ch1 <= feature_map_7_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch1 <= memory_select_0[119:108];
                else
                    feature_map_6_ch1 <= feature_map_7_ch1;
            end
            default:
                feature_map_6_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_6_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_7_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch1 <= memory_select_2[131:120];
                else
                    feature_map_7_ch1 <= feature_map_8_ch1;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch1 <= memory_select_2[107:96];
                else
                    feature_map_7_ch1 <= feature_map_8_ch1;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch1 <= memory_select_0[131:120];
                else
                    feature_map_7_ch1 <= feature_map_8_ch1;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch1 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch1 <= memory_select_0[107:96];
                else
                    feature_map_7_ch1 <= feature_map_8_ch1;
            end
            default:
                feature_map_7_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_7_ch1 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_8_ch1 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch1 <= memory_select_3[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch1 <= memory_select_3[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch1 <= memory_select_2[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch1 <= memory_select_2[131:120];
                    default:
                        feature_map_8_ch1 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch1 <= memory_select_3[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch1 <= memory_select_3[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch1 <= memory_select_2[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch1 <= memory_select_2[107:96];
                    default:
                        feature_map_8_ch1 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch1 <= memory_select_1[143:132];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch1 <= memory_select_1[131:120];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch1 <= memory_select_0[143:132];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch1 <= memory_select_0[131:120];
                    default:
                        feature_map_8_ch1 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch1 <= memory_select_1[119:108];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch1 <= memory_select_1[107:96];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch1 <= memory_select_0[119:108];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch1 <= memory_select_0[107:96];
                    default:
                        feature_map_8_ch1 <= 12'd0;
                endcase
            end
            default:
                feature_map_8_ch1 <= 12'd0;
        endcase
    end
    else
        feature_map_8_ch1 <= 12'd0;
end

//------------ch2------------//
always @(posedge clk )
begin
    if(!rst_n)
        feature_map_0_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch2 <= memory_select_0[95:84];
                else
                    feature_map_0_ch2 <= feature_map_1_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch2 <= memory_select_0[71:60];
                else
                    feature_map_0_ch2 <= feature_map_1_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch2 <= memory_select_2[95:84];
                else
                    feature_map_0_ch2 <= feature_map_1_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch2 <= memory_select_2[71:60];
                else
                    feature_map_0_ch2 <= feature_map_1_ch2;
            end
            default:
                feature_map_0_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_0_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_1_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch2 <= memory_select_0[83:72];
                else
                    feature_map_1_ch2 <= feature_map_2_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch2 <= memory_select_0[59:48];
                else
                    feature_map_1_ch2 <= feature_map_2_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch2 <= memory_select_2[83:72];
                else
                    feature_map_1_ch2 <= feature_map_2_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch2 <= memory_select_2[59:48];
                else
                    feature_map_1_ch2 <= feature_map_2_ch2;
            end
            default:
                feature_map_1_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_1_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_2_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch2 <= memory_select_1[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch2 <= memory_select_1[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch2 <= memory_select_0[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch2 <= memory_select_0[83:72];
                    default:
                        feature_map_2_ch2 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch2 <= memory_select_1[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch2 <= memory_select_1[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch2 <= memory_select_0[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch2 <= memory_select_0[59:48];
                    default:
                        feature_map_2_ch2 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch2 <= memory_select_3[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch2 <= memory_select_3[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch2 <= memory_select_2[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch2 <= memory_select_2[83:72];
                    default:
                        feature_map_2_ch2 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch2 <= memory_select_3[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch2 <= memory_select_3[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch2 <= memory_select_2[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch2 <= memory_select_2[59:48];
                    default:
                        feature_map_2_ch2 <= 12'd0;
                endcase
            end
            default:
                feature_map_2_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_2_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_3_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch2 <= memory_select_0[71:60];
                else
                    feature_map_3_ch2 <= feature_map_4_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch2 <= memory_select_2[95:84];
                else
                    feature_map_3_ch2 <= feature_map_4_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch2 <= memory_select_2[71:60];
                else
                    feature_map_3_ch2 <= feature_map_4_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch2 <= memory_select_0[95:84];
                else
                    feature_map_3_ch2 <= feature_map_4_ch2;
            end
            default:
                feature_map_3_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_3_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_4_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch2 <= memory_select_0[59:48];
                else
                    feature_map_4_ch2 <= feature_map_5_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch2 <= memory_select_2[83:72];
                else
                    feature_map_4_ch2 <= feature_map_5_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch2 <= memory_select_2[59:48];
                else
                    feature_map_4_ch2 <= feature_map_5_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch2 <= memory_select_0[83:72];
                else
                    feature_map_4_ch2 <= feature_map_5_ch2;
            end
            default:
                feature_map_4_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_4_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_5_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch2 <= memory_select_1[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch2 <= memory_select_1[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch2 <= memory_select_0[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch2 <= memory_select_0[59:48];
                    default:
                        feature_map_5_ch2 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch2 <= memory_select_3[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch2 <= memory_select_3[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch2 <= memory_select_2[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch2 <= memory_select_2[83:72];
                    default:
                        feature_map_5_ch2 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch2 <= memory_select_3[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch2 <= memory_select_3[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch2 <= memory_select_2[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch2 <= memory_select_2[59:48];
                    default:
                        feature_map_5_ch2 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch2 <= memory_select_1[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch2 <= memory_select_1[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch2 <= memory_select_0[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch2 <= memory_select_0[83:72];
                    default:
                        feature_map_5_ch2 <= 12'd0;
                endcase
            end
            default:
                feature_map_5_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_5_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_6_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch2 <= memory_select_2[95:84];
                else
                    feature_map_6_ch2 <= feature_map_7_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch2 <= memory_select_2[71:60];
                else
                    feature_map_6_ch2 <= feature_map_7_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch2 <= memory_select_0[95:84];
                else
                    feature_map_6_ch2 <= feature_map_7_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch2 <= memory_select_0[71:60];
                else
                    feature_map_6_ch2 <= feature_map_7_ch2;
            end
            default:
                feature_map_6_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_6_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_7_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch2 <= memory_select_2[83:72];
                else
                    feature_map_7_ch2 <= feature_map_8_ch2;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch2 <= memory_select_2[59:48];
                else
                    feature_map_7_ch2 <= feature_map_8_ch2;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch2 <= memory_select_0[83:72];
                else
                    feature_map_7_ch2 <= feature_map_8_ch2;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch2 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch2 <= memory_select_0[59:48];
                else
                    feature_map_7_ch2 <= feature_map_8_ch2;
            end
            default:
                feature_map_7_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_7_ch2 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_8_ch2 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch2 <= memory_select_3[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch2 <= memory_select_3[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch2 <= memory_select_2[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch2 <= memory_select_2[83:72];
                    default:
                        feature_map_8_ch2 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch2 <= memory_select_3[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch2 <= memory_select_3[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch2 <= memory_select_2[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch2 <= memory_select_2[59:48];
                    default:
                        feature_map_8_ch2 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch2 <= memory_select_1[95:84];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch2 <= memory_select_1[83:72];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch2 <= memory_select_0[95:84];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch2 <= memory_select_0[83:72];
                    default:
                        feature_map_8_ch2 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch2 <= memory_select_1[71:60];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch2 <= memory_select_1[59:48];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch2 <= memory_select_0[71:60];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch2 <= memory_select_0[59:48];
                    default:
                        feature_map_8_ch2 <= 12'd0;
                endcase
            end
            default:
                feature_map_8_ch2 <= 12'd0;
        endcase
    end
    else
        feature_map_8_ch2 <= 12'd0;
end
//======//

//------------ch3------------//
always @(posedge clk )
begin
    if(!rst_n)
        feature_map_0_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch3 <= memory_select_0[47:36];
                else
                    feature_map_0_ch3 <= feature_map_1_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch3 <= memory_select_0[23:12];
                else
                    feature_map_0_ch3 <= feature_map_1_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch3 <= memory_select_2[47:36];
                else
                    feature_map_0_ch3 <= feature_map_1_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_0_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_0_ch3 <= memory_select_2[23:12];
                else
                    feature_map_0_ch3 <= feature_map_1_ch3;
            end
            default:
                feature_map_0_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_0_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_1_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch3 <= memory_select_0[35:24];
                else
                    feature_map_1_ch3 <= feature_map_2_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch3 <= memory_select_0[11:0];
                else
                    feature_map_1_ch3 <= feature_map_2_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch3 <= memory_select_2[35:24];
                else
                    feature_map_1_ch3 <= feature_map_2_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_1_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_1_ch3 <= memory_select_2[11:0];
                else
                    feature_map_1_ch3 <= feature_map_2_ch3;
            end
            default:
                feature_map_1_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_1_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_2_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch3 <= memory_select_1[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch3 <= memory_select_1[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch3 <= memory_select_0[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch3 <= memory_select_0[35:24];
                    default:
                        feature_map_2_ch3 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch3 <= memory_select_1[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch3 <= memory_select_1[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch3 <= memory_select_0[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch3 <= memory_select_0[11:0];
                    default:
                        feature_map_2_ch3 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch3 <= memory_select_3[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch3 <= memory_select_3[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch3 <= memory_select_2[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch3 <= memory_select_2[35:24];
                    default:
                        feature_map_2_ch3 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_2_ch3 <= memory_select_3[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_2_ch3 <= memory_select_3[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_2_ch3 <= memory_select_2[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_2_ch3 <= memory_select_2[11:0];
                    default:
                        feature_map_2_ch3 <= 12'd0;
                endcase
            end
            default:
                feature_map_2_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_2_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_3_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch3 <= memory_select_0[23:12];
                else
                    feature_map_3_ch3 <= feature_map_4_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch3 <= memory_select_2[47:36];
                else
                    feature_map_3_ch3 <= feature_map_4_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch3 <= memory_select_2[23:12];
                else
                    feature_map_3_ch3 <= feature_map_4_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_3_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_3_ch3 <= memory_select_0[47:36];
                else
                    feature_map_3_ch3 <= feature_map_4_ch3;
            end
            default:
                feature_map_3_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_3_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_4_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch3 <= memory_select_0[11:0];
                else
                    feature_map_4_ch3 <= feature_map_5_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch3 <= memory_select_2[35:24];
                else
                    feature_map_4_ch3 <= feature_map_5_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch3 <= memory_select_2[11:0];
                else
                    feature_map_4_ch3 <= feature_map_5_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_4_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_4_ch3 <= memory_select_0[35:24];
                else
                    feature_map_4_ch3 <= feature_map_5_ch3;
            end
            default:
                feature_map_4_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_4_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_5_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch3 <= memory_select_1[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch3 <= memory_select_1[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch3 <= memory_select_0[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch3 <= memory_select_0[11:0];
                    default:
                        feature_map_5_ch3 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch3 <= memory_select_3[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch3 <= memory_select_3[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch3 <= memory_select_2[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch3 <= memory_select_2[35:24];
                    default:
                        feature_map_5_ch3 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch3 <= memory_select_3[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch3 <= memory_select_3[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch3 <= memory_select_2[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch3 <= memory_select_2[11:0];
                    default:
                        feature_map_5_ch3 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_5_ch3 <= memory_select_1[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_5_ch3 <= memory_select_1[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_5_ch3 <= memory_select_0[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_5_ch3 <= memory_select_0[35:24];
                    default:
                        feature_map_5_ch3 <= 12'd0;
                endcase
            end
            default:
                feature_map_5_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_5_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_6_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch3 <= memory_select_2[47:36];
                else
                    feature_map_6_ch3 <= feature_map_7_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch3 <= memory_select_2[23:12];
                else
                    feature_map_6_ch3 <= feature_map_7_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch3 <= memory_select_0[47:36];
                else
                    feature_map_6_ch3 <= feature_map_7_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_6_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_6_ch3 <= memory_select_0[23:12];
                else
                    feature_map_6_ch3 <= feature_map_7_ch3;
            end
            default:
                feature_map_6_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_6_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_7_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch3 <= memory_select_2[35:24];
                else
                    feature_map_7_ch3 <= feature_map_8_ch3;
            end
            5'd1,5'd5,5'd9:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch3 <= memory_select_2[11:0];
                else
                    feature_map_7_ch3 <= feature_map_8_ch3;
            end
            5'd2,5'd6,5'd10:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch3 <= memory_select_0[35:24];
                else
                    feature_map_7_ch3 <= feature_map_8_ch3;
            end
            5'd3,5'd7,5'd11:
            begin
                if(cycle_counter == 5'd0)
                    feature_map_7_ch3 <= 12'd0;
                else if(cycle_counter == 5'd3)
                    feature_map_7_ch3 <= memory_select_0[11:0];
                else
                    feature_map_7_ch3 <= feature_map_8_ch3;
            end
            default:
                feature_map_7_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_7_ch3 <= 12'd0;
end

always @(posedge clk )
begin
    if(!rst_n)
        feature_map_8_ch3 <= 12'd0;
    else if(state == conv1 || state == conv2 ||  state == conv3)
    begin
        case(cycle_counter_c)
            5'd0,5'd4,5'd8:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch3 <= memory_select_3[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch3 <= memory_select_3[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch3 <= memory_select_2[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch3 <= memory_select_2[35:24];
                    default:
                        feature_map_8_ch3 <= 12'd0;
                endcase
            end
            5'd1,5'd5,5'd9:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch3 <= memory_select_3[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch3 <= memory_select_3[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch3 <= memory_select_2[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch3 <= memory_select_2[11:0];
                    default:
                        feature_map_8_ch3 <= 12'd0;
                endcase
            end
            5'd2,5'd6,5'd10:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch3 <= memory_select_1[47:36];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch3 <= memory_select_1[35:24];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch3 <= memory_select_0[47:36];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch3 <= memory_select_0[35:24];
                    default:
                        feature_map_8_ch3 <= 12'd0;
                endcase
            end
            5'd3,5'd7,5'd11:
            begin
                case(cycle_counter)
                    5'd3,5'd7,5'd11:
                        feature_map_8_ch3 <= memory_select_1[23:12];
                    5'd4,5'd8,5'd12:
                        feature_map_8_ch3 <= memory_select_1[11:0];
                    5'd5,5'd9,5'd13:
                        feature_map_8_ch3 <= memory_select_0[23:12];
                    5'd6,5'd10,5'd14:
                        feature_map_8_ch3 <= memory_select_0[11:0];
                    default:
                        feature_map_8_ch3 <= 12'd0;
                endcase
            end
            default:
                feature_map_8_ch3 <= 12'd0;
        endcase
    end
    else
        feature_map_8_ch3 <= 12'd0;
end
//======//
integer i,j;
assign cycle_counter_sub4 = cycle_counter - 5'd4;
assign cycle_counter_double = cycle_counter << 1;
assign cycle_counter_c_double = cycle_counter_c << 1;
//------pooling-------//
always @(posedge clk )
begin
    if(!rst_n)
    begin
        for(i = 0 ; i <= 7 ; i = i + 1)
        begin
            for(j = 0 ; j <= 7 ; j = j + 1)
            begin
                pooling_reg[i][j] <= 25'd0;
            end
        end
    end
    else if(state == conv3)
    begin
        if(addr_counter == 6'd0 && cycle_counter == 5'd0 && cycle_counter_c == 5'd0)
        begin
            for(i = 0 ; i <= 7 ; i = i + 1)
            begin
                for(j = 0 ; j <= 7 ; j = j + 1)
                begin
                    pooling_reg[i][j] <= 25'd0;
                end
            end
        end
        else if(cycle_counter >= 5'd4 && cycle_counter <= 5'd11)
        begin
            if(addr_counter == 6'd2)
                pooling_reg[cycle_counter_c] [cycle_counter_sub4] <= relu;
            else
                pooling_reg[cycle_counter_c] [cycle_counter_sub4] <= mul_result_add + pooling_reg[cycle_counter_c] [cycle_counter_sub4];
        end
        else
            pooling_reg[cycle_counter_c] [cycle_counter_sub4] <= pooling_reg[cycle_counter_c] [cycle_counter_sub4];
    end

    else if(state == pooling)
    begin
        pooling_reg[cycle_counter_c] [cycle_counter] <= pooling_result;
    end
    else
        pooling_reg[cycle_counter_c] [cycle_counter] <= pooling_reg[cycle_counter_c] [cycle_counter];
end

always @(*)
begin
    if(state == pooling)
    begin
        if(cycle_counter == 5'd4)
            pooling_result = 25'd0;
        else
            pooling_result = (pooling_reg[cycle_counter_c_double][cycle_counter_double] + pooling_reg[cycle_counter_c_double][cycle_counter_double + 5'd1] + pooling_reg[cycle_counter_c_double + 5'd1][cycle_counter_double] + pooling_reg[cycle_counter_c_double + 5'd1][cycle_counter_double + 5'd1] ) >> 2;
    end
    else
        pooling_result = 25'd0;
end
assign pooling_result_12bits = pooling_result[11:0];





//---------------------------//
always @(posedge clk )
begin
    if(!rst_n)
        busy <= 1'd1;
    else
        busy <= 1'd0;
end


always @(posedge clk )
begin
    if(!rst_n)
        valid <= 1'd0;
    else if(state == unshuffle && data_counter == 10'd785)
        valid <= 1'd0;
    else if(state == conv1 && cycle_counter_c == 5'd11 && cycle_counter == 5'd16 && sram_raddr_bias == 6'd3)
        valid <= 1'd0;
    else if(state == conv2 &&  cycle_counter_c == 5'd9 && cycle_counter == 5'd14 && sram_raddr_bias == 6'd15)
        valid <= 1'd0;
    else if(state == pooling && cycle_counter_c == 5'd3 && cycle_counter == 5'd4 && sram_waddr_b == 6'd11 && cycle_counter_o == 4'd3)
        valid <= 1'd1;
    else
        valid <= 1'd0;
end










endmodule






















