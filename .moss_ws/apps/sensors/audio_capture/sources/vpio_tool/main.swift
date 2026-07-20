// vpio_tool — macOS 系统级回声消除(VPIO)拾音小工具(议题5 定稿)。
//
// 唯一工作:开 AVAudioEngine voice-processing 输入(系统"会议模式" AEC),
// 把消完回声的干净 PCM 不停吐到 stdout。协议:
//   首行  JSON {"rate":N,"channels":1,"dtype":"s16le"}\n  —— 格式由系统决定,工具自报
//   之后  裸 PCM (int16 LE, mono, 交错)
// 日志走 stderr。父进程死 → 管道断 → 写失败退出(生命周期天然绑定)。
//
// 编译:swiftc -O main.swift -o vpio_tool(Python 侧 macos_vpio.py 自动做,带缓存)。
// AEC 生效前提:TTS 播到同一默认输出设备即可,零接线;戴耳机无回声可消,无碍。

import AVFoundation
import Foundation

func log(_ msg: String) {
    FileHandle.standardError.write(("[vpio_tool] " + msg + "\n").data(using: .utf8)!)
}

let engine = AVAudioEngine()
let input = engine.inputNode

do {
    // 必须在读取 outputFormat 之前开 VPIO —— 开启会改变 inputNode 的输出格式。
    try input.setVoiceProcessingEnabled(true)
} catch {
    log("setVoiceProcessingEnabled failed: \(error)")
    exit(2)
}

let hwFormat = input.outputFormat(forBus: 0)
guard hwFormat.sampleRate > 0 else {
    log("input node reports zero sample rate — no input device? (mic permission?)")
    exit(3)
}
let rate = Int(hwFormat.sampleRate)

guard let outFormat = AVAudioFormat(
    commonFormat: .pcmFormatInt16, sampleRate: hwFormat.sampleRate,
    channels: 1, interleaved: true
), let converter = AVAudioConverter(from: hwFormat, to: outFormat) else {
    log("failed to build int16 mono converter from \(hwFormat)")
    exit(4)
}

let stdout = FileHandle.standardOutput
stdout.write("{\"rate\":\(rate),\"channels\":1,\"dtype\":\"s16le\"}\n".data(using: .utf8)!)

input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
    let capacity = AVAudioFrameCount(buffer.frameLength)
    guard capacity > 0,
          let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return }
    var consumed = false
    var convError: NSError?
    converter.convert(to: out, error: &convError) { _, status in
        if consumed {
            status.pointee = .noDataNow
            return nil
        }
        consumed = true
        status.pointee = .haveData
        return buffer
    }
    if let e = convError {
        log("convert error: \(e)")
        return
    }
    guard out.frameLength > 0, let ch = out.int16ChannelData else { return }
    let data = Data(bytes: ch[0], count: Int(out.frameLength) * MemoryLayout<Int16>.size)
    do {
        try stdout.write(contentsOf: data)
    } catch {
        // 管道断 = 父进程退出,正常终点。
        log("stdout closed, exiting")
        exit(0)
    }
}

do {
    try engine.start()
} catch {
    log("engine start failed: \(error)")
    exit(5)
}
log("running: VPIO input at \(rate) Hz → int16 mono stdout")

dispatchMain()
