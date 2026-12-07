"""Manual smoke check for the optional Hunyuan3D shape dependency."""


def main():
    from app import hunyuan_engine
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    print('形状管线导入 OK', Hunyuan3DDiTFlowMatchingPipeline.__name__)
    print('本地权重就绪', hunyuan_engine.is_available())


if __name__ == '__main__':
    main()
