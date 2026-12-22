import { analyzer, type Model, type TestResults } from './inference'
import type { Node } from './graph'

async function load(name: string): Promise<Model> {
  const response = await fetch('/models/' + name + '.json')
  if (!response.ok) throw new Error('Model unavailable')
  return response.json()
}

async function start() {
  const [recognition, counter] = await Promise.all([load('recognition'), load('counter')])
  const analyze = analyzer(recognition, counter)
  self.onmessage = ({ data }: MessageEvent<Node[]>) => {
    self.postMessage({ result: analyze(data) })
  }
  const results: TestResults = {
    recognition: { accuracy: recognition.accuracy, testSize: recognition.testSize },
    counter: { accuracy: counter.accuracy, testSize: counter.testSize },
  }
  self.postMessage({ ready: true, results })
}
start().catch(() => self.postMessage({ failed: true }))
