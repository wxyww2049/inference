import torch

class MetaData:
    def __init__(
        self,
        base_lon=180,
        base_lat=90,
        max_gsd=10.,
        scale=1000,
        use_tensor: bool = False,
    ):  
        self.use_tensor = use_tensor
        if use_tensor:
            self.base_tensor = torch.tensor([base_lon + 180, base_lat + 90, max_gsd, 2100])
        else:
            self.base_lon = base_lon
            self.base_lat = base_lat
            self.max_gsd = max_gsd
        self.scale = scale
    
    def normalize(self, metadata):
        if self.use_tensor:
            return (metadata / self.base_tensor)
        else:
            lon, lat, gsd, year = metadata
            lon = lon / (180 + self.base_lon)
            lat = lat / (90 + self.base_lat)
            gsd = gsd / self.max_gsd
            year = year / 2100
            return torch.tensor([lon, lat, gsd, year])
            

    def unnormalize(self, metadata, is_print=False):
        lon, lat, gsd, year = metadata
        lon = lon / self.scale * (180 + self.base_lon) - (self.base_lon if is_print else 0)
        lat = lat / self.scale * (90 + self.base_lat) - (self.base_lat if is_print else 0)
        gsd = gsd / self.scale * self.max_gsd
        year = year / self.scale * 2100 + (self.base_year if is_print else 0)

        return torch.tensor([lon, lat, gsd, year])
    
    def text_formatting(self, metadata):
        gsd = float(metadata["gsd"])
        lon = metadata["lon"]
        lat = metadata["lat"]

        text_caption = f'A satellite image of {metadata['city']} at a resolution of {round(gsd, 5)}. The longitude, latitude is {lon}, {lat}.'
        
        return text_caption
    
    def embedding(self, metadata):
        return self.normalize(metadata), self.text_formatting(metadata)
        
